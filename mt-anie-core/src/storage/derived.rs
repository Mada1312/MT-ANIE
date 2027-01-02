//! Write-time relationships. These rows never change the supplied Evidence.
use super::{Param, Storage};
use crate::types::{Error, Evidence, Query, Record, Result};
use crate::unicode_tables::is_word;

const MAX_TERMS: usize = 32;
const MAX_MATCHES: usize = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinkReason {
    /// An exact reference to an existing key in this chat.
    Key,
    /// The immediately preceding write in this chat.
    Conversation,
    /// The effective predecessor of this version at insertion time.
    Supersedes,
}

/// A write-time observation. The target is historical, not a current answer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DerivedLink {
    pub reason: LinkReason,
    pub target: Record,
}

pub(super) const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS anie_link (
 source INTEGER NOT NULL REFERENCES event(seq) ON DELETE CASCADE,
 target INTEGER NOT NULL REFERENCES event(seq) ON DELETE CASCADE,
 reason TEXT NOT NULL CHECK(reason IN ('key','conversation','supersedes')),
 ordinal INTEGER NOT NULL CHECK(ordinal BETWEEN 0 AND 7),
 PRIMARY KEY(source,ordinal), CHECK(target < source)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS anie_link_target ON anie_link(target);
";

/// Exact, case-sensitive identifiers. Double brackets quote a multiword key.
/// No fuzzy match, synonym, substring, or cross-conversation lookup.
fn references(e: &Evidence) -> Vec<&str> {
    let mut keys = Vec::new();
    let mut rest = e.body();
    let mut can_quote = true;
    while !rest.is_empty() && keys.len() < MAX_TERMS {
        // A failed delimiter search proves that no suffix can close
        // another quote. Do not rescan a long run of opening brackets.
        let mut quoted = None;
        if can_quote {
            if let Some(suffix) = rest.strip_prefix("[[") {
                quoted = suffix.split_once("]]");
                can_quote = quoted.is_some();
            }
        }
        let part = if let Some((key, tail)) = quoted {
            rest = tail;
            key
        } else {
            let end = rest.find(|c| !is_word(c) && c != '-').unwrap_or(rest.len());
            if end == 0 {
                rest = &rest[rest.chars().next().unwrap().len_utf8()..];
                continue;
            }
            let (term, tail) = rest.split_at(end);
            rest = tail;
            term
        };
        if part != e.key() && crate::types::ident(part).is_ok() && !keys.contains(&part) {
            keys.push(part);
        }
    }
    keys
}

impl Storage {
    pub(super) fn derive(&self, chat: i64, source: i64, e: &Evidence) -> Result<()> {
        let mut ordinal = 0;
        let mut save = |reason: &str, target: i64| -> Result<()> {
            self.db.execute(
                "INSERT INTO anie_link(source,target,reason,ordinal) VALUES(?,?,?,?)",
                &[Param::Int(source), Param::Int(target), Param::Text(reason), Param::Int(ordinal)],
            )?;
            ordinal += 1;
            Ok(())
        };
        let previous = self.db.query(
            "SELECT seq FROM event WHERE chat=? AND seq<? ORDER BY seq DESC LIMIT 1",
            &[Param::Int(chat), Param::Int(source)],
        )?;
        if let Some(row) = previous.first() {
            save("conversation", row.values[0].as_int().ok_or_else(invalid)?)?;
        } else {
            return Ok(());
        }
        let head = |key: &str| -> Result<Option<i64>> {
            let rows = self.db.query(
                "SELECT seq FROM event WHERE chat=? AND key=? AND effective<=? AND seq<? \
                 ORDER BY effective DESC,seq DESC LIMIT 1",
                &[Param::Int(chat), Param::Text(key), Param::Int(e.effective()), Param::Int(source)],
            )?;
            rows.first().map(|r| r.values[0].as_int().ok_or_else(invalid)).transpose()
        };
        if !e.key().is_empty() {
            if let Some(target) = head(e.key())? {
                save("supersedes", target)?;
            }
        }
        let mut matched = 0;
        for key in references(e) {
            if let Some(target) = head(key)? {
                save("key", target)?;
                matched += 1;
                if matched == MAX_MATCHES {
                    break;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn derived(&self, pair: (i64, &str), source: i64, q: &Query) -> Result<Vec<DerivedLink>> {
        // Drive the join from the (source, ordinal) prefix. A target-first
        // plan walks chat history before applying the eight-row limit.
        let rows = self.db.query(
            "SELECT l.reason,t.seq,t.uid,t.body,t.key,t.effective,t.links \
             FROM anie_link l CROSS JOIN event s ON s.seq=l.source CROSS JOIN event t ON t.seq=l.target \
             WHERE s.chat=? AND t.chat=s.chat AND l.source=? AND s.seq<=? AND s.effective<=? \
             AND t.seq<s.seq AND t.effective<=? ORDER BY l.ordinal LIMIT 8",
            &[Param::Int(pair.0), Param::Int(source), Param::Int(q.known()),
              Param::Int(q.at()), Param::Int(q.at())],
        )?;
        rows.iter().map(|row| {
            let reason = match row.values[0].as_text()? {
                Some("key") => LinkReason::Key,
                Some("conversation") => LinkReason::Conversation,
                Some("supersedes") => LinkReason::Supersedes,
                _ => return Err(invalid()),
            };
            Ok(DerivedLink { reason, target: Self::record(pair.1, row, 1)? })
        }).collect()
    }
}

fn invalid() -> Error {
    Error::Sqlite("invalid derived link".into())
}

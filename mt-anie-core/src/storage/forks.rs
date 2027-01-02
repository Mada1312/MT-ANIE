//! SQLite delta storage for named, single-conversation forks.
use super::{links_json, Param, Storage, COLS};
use crate::{Access, Error, Evidence, Record, Result};

mod merge;
mod snapshot;
pub use merge::{ConflictReason, ForkConflict, MergeOutcome};

pub(super) const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS anie_fork (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 chat INTEGER NOT NULL REFERENCES chat(id) ON DELETE CASCADE,
 name TEXT NOT NULL, base INTEGER NOT NULL CHECK(base >= 0),
 generation TEXT NOT NULL DEFAULT (hex(randomblob(16))),
 UNIQUE(chat,name)
);
CREATE TABLE IF NOT EXISTS anie_stage (
 branch INTEGER NOT NULL REFERENCES anie_fork(id) ON DELETE CASCADE,
 ordinal INTEGER NOT NULL CHECK(ordinal BETWEEN 1 AND 2048),
 uid TEXT NOT NULL, body TEXT NOT NULL, key TEXT NOT NULL,
 effective INTEGER NOT NULL, links TEXT NOT NULL,
 PRIMARY KEY(branch,ordinal), UNIQUE(branch,uid)
) WITHOUT ROWID;
";

/// A versioned handle, never an authorization grant. The generation guards
/// against accidental handle reuse across databases. It has no ranking role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fork {
    id: i64,
    parent: i64,
    generation: String,
    pub(crate) tenant: String,
    pub(crate) chat: String,
    pub(crate) name: String,
    base: i64,
    pub(crate) revision: i64,
}

fn invalid() -> Error {
    Error::Sqlite("invalid branch state".into())
}

impl Fork {
    /// Last parent sequence included. Branch-local sequences start at base + 1.
    pub fn base(&self) -> i64 {
        self.base
    }

    pub(crate) fn load(s: &Storage, a: &Access, chat: &str, name: &str, create: bool) -> Result<Self> {
        crate::types::ident(chat)?;
        crate::types::ident(name)?;
        if !a.read().iter().any(|c| c == chat) || !a.write().iter().any(|c| c == chat) {
            return Err(Error::Permission("fork requires both conversation grants".into()));
        }
        let missing = || Error::Value("unknown fork".into());
        let parent = s.chat(a.tenant(), chat, create)?.ok_or_else(missing)?;
        if create {
            s.db.execute(
                "INSERT INTO anie_fork(chat,name,base) \
                 SELECT ?,?,coalesce(max(seq),0) FROM event WHERE chat=?",
                &[Param::Int(parent), Param::Text(name), Param::Int(parent)],
            )?;
        }
        let rows = s.db.query(
            "SELECT f.id,f.base,f.generation,count(d.ordinal),coalesce(max(d.ordinal),0) \
             FROM anie_fork f LEFT JOIN anie_stage d ON d.branch=f.id \
             WHERE f.chat=? AND f.name=? GROUP BY f.id",
            &[Param::Int(parent), Param::Text(name)],
        )?;
        let row = rows.first().ok_or_else(missing)?;
        let int = |n: usize| row.values[n].as_int().ok_or_else(invalid);
        let revision = int(3)?;
        let base = int(1)?;
        let generation = row.values[2].as_text()?.ok_or_else(invalid)?;
        if base < 0 || revision != int(4)? || revision > 2048
            || generation.len() != 32 || base.checked_add(revision).is_none()
        {
            return Err(invalid());
        }
        // A nonexistent cut would hide post-fork edits during conflict checks.
        if base != 0 && s.db.query(
            "SELECT 1 FROM event WHERE chat=? AND seq=?",
            &[Param::Int(parent), Param::Int(base)],
        )?.is_empty() {
            return Err(invalid());
        }
        Ok(Self {
            id: int(0)?, parent, generation: generation.into(), tenant: a.tenant().into(),
            chat: chat.into(), name: name.into(), base, revision,
        })
    }

    pub(crate) fn check(&self, s: &Storage, a: &Access) -> Result<()> {
        if self.tenant != a.tenant() {
            return Err(Error::Permission("fork tenant mismatch".into()));
        }
        if Self::load(s, a, &self.chat, &self.name, false)? != *self {
            return Err(Error::Value("stale fork handle, reopen before proceeding".into()));
        }
        Ok(())
    }

    fn sequence(&self, ordinal: i64) -> Result<i64> {
        self.base.checked_add(ordinal).ok_or_else(invalid)
    }

    pub(crate) fn append(&self, s: &Storage, e: &Evidence) -> Result<(i64, i64)> {
        if self.chat != e.chat() {
            return Err(Error::Permission("fork conversation mismatch".into()));
        }
        let existing = s.db.query(
            &format!("SELECT {COLS} FROM event WHERE chat=? AND uid=? AND seq<=? \
                      UNION ALL SELECT ?+ordinal,uid,body,key,effective,links FROM anie_stage \
                      WHERE branch=? AND uid=?"),
            &[Param::Int(self.parent), Param::Text(e.id()), Param::Int(self.base),
              Param::Int(self.base), Param::Int(self.id), Param::Text(e.id())],
        )?;
        if let Some(row) = existing.first() {
            let r = Storage::record(&self.chat, row, 0)?;
            if existing.len() != 1 || r.evidence() != e {
                return Err(Error::Value("evidence id reused with different data".into()));
            }
            return Ok((r.seq(), self.revision));
        }
        if self.revision >= 2048 {
            return Err(Error::Value("fork is full".into()));
        }
        let ordinal = self.revision + 1;
        let links = links_json::dumps(e.links());
        s.db.execute(
            "INSERT INTO anie_stage(branch,ordinal,uid,body,key,effective,links) VALUES(?,?,?,?,?,?,?)",
            &[Param::Int(self.id), Param::Int(ordinal), Param::Text(e.id()), Param::Text(e.body()),
              Param::Text(e.key()), Param::Int(e.effective()), Param::Text(&links)],
        )?;
        Ok((self.sequence(ordinal)?, ordinal))
    }

    fn edits(&self, s: &Storage) -> Result<Vec<Record>> {
        let rows = s.db.query(
            "SELECT ordinal,uid,body,key,effective,links FROM anie_stage \
             WHERE branch=? ORDER BY ordinal LIMIT 2049", &[Param::Int(self.id)],
        )?;
        if rows.len() as i64 != self.revision {
            return Err(invalid());
        }
        rows.iter().enumerate().map(|(i, row)| {
            let r = Storage::record(&self.chat, row, 0)?;
            if r.seq() != i as i64 + 1 {
                return Err(invalid());
            }
            Ok(r)
        }).collect()
    }

    pub(crate) fn remove(&self, s: &Storage) -> Result<()> {
        s.db.execute("DELETE FROM anie_fork WHERE id=?", &[Param::Int(self.id)])?;
        Ok(())
    }
}

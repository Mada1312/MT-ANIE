//! Mirrors reference-python/mt_anie/storage.py: same schema, pragmas, queries and FTS5
//! per-chat tables, over the same system SQLite.

use crate::links_json::{self, Link};
use crate::sqlite::{Connection, Param, Row, Value};
use crate::types::{fts_words, Error, Evidence, Query, Record, Result};
use std::collections::HashMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS chat (
 id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, name TEXT NOT NULL,
 UNIQUE(tenant,name)
);
CREATE TABLE IF NOT EXISTS event (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, chat INTEGER NOT NULL REFERENCES chat ON DELETE CASCADE,
 uid TEXT NOT NULL, body TEXT NOT NULL, key TEXT NOT NULL, effective INTEGER NOT NULL,
 links TEXT NOT NULL, UNIQUE(chat,uid)
);
CREATE INDEX IF NOT EXISTS event_key ON event(chat,key,effective DESC,seq DESC);
CREATE INDEX IF NOT EXISTS event_time ON event(chat,seq DESC);
";

const COLS: &str = "seq,uid,body,key,effective,links";

pub(crate) struct Storage {
    pub(crate) db: Connection,
    /// Grouped mode: deferred FTS rows per chat, flushed inside the batch tx.
    pub(crate) pending: Option<HashMap<i64, Vec<(i64, String)>>>,
    pub(crate) grouped: bool,
}

impl Storage {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let db = Connection::open(path)?;
        Self::apply_connection_pragmas(&db)?;
        db.exec_script(SCHEMA)?;
        Ok(Self {
            db,
            pending: None,
            grouped: false,
        })
    }

    /// Connection pragmas, identical to Python storage.py. Extracted
    /// so a test can start from secure_delete=OFF and prove this code
    /// turns it ON: on Ubuntu, SQLite is compiled with SECURE_DELETE
    /// as the default, so a byte-absence test alone passes even if
    /// this pragma line is deleted.
    pub(crate) fn apply_connection_pragmas(db: &Connection) -> Result<()> {
        db.exec_script(
            "PRAGMA foreign_keys=ON; PRAGMA secure_delete=ON; PRAGMA trusted_schema=OFF;",
        )
    }

    /// Python `Storage.tx`: BEGIN [IMMEDIATE], commit on success,
    /// rollback on ANY failure — including a failed COMMIT and a
    /// panic — then propagate. A failed COMMIT (e.g. SQLITE_BUSY
    /// because a reader still holds a SHARED lock) leaves the
    /// transaction open in SQLite; without the rollback the
    /// connection stays wedged in a transaction and blocks other
    /// writers indefinitely.
    pub(crate) fn tx<T>(
        &mut self,
        write: bool,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.db
            .exec_script(if write { "BEGIN IMMEDIATE" } else { "BEGIN" })?;
        match catch_unwind(AssertUnwindSafe(|| f(self))) {
            Ok(Ok(v)) => match self.db.exec_script("COMMIT") {
                Ok(()) => Ok(v),
                Err(e) => {
                    let _ = self.db.exec_script("ROLLBACK");
                    Err(e)
                }
            },
            Ok(Err(e)) => {
                let _ = self.db.exec_script("ROLLBACK");
                Err(e)
            }
            Err(payload) => {
                let _ = self.db.exec_script("ROLLBACK");
                resume_unwind(payload)
            }
        }
    }

    pub(crate) fn chat(
        &self,
        tenant: &str,
        name: &str,
        create: bool,
    ) -> Result<Option<i64>> {
        let rows = self.db.query(
            "SELECT id FROM chat WHERE tenant=? AND name=?",
            &[Param::Text(tenant), Param::Text(name)],
        )?;
        if let Some(row) = rows.first() {
            return match row.values.first().and_then(Value::as_int) {
                Some(id) => Ok(Some(id)),
                None => Err(Error::Sqlite("invalid chat id".into())),
            };
        }
        if !create {
            return Ok(None);
        }
        let chat_id = self.db.execute(
            "INSERT INTO chat(tenant,name) VALUES (?,?)",
            &[Param::Text(tenant), Param::Text(name)],
        )?;
        self.db.exec_script(&format!(
            "CREATE VIRTUAL TABLE f{chat_id} USING fts5(body, tokenize='unicode61')"
        ))?;
        self.db.exec_script(&format!(
            "INSERT INTO f{chat_id}(f{chat_id},rank) VALUES('secure-delete',1)"
        ))?;
        Ok(Some(chat_id))
    }

    /// Python `Storage.record`: `Record(seq, Evidence(uid, name, body,
    /// key, effective, tuple(json.loads(links))))`. Every stored value
    /// is validated exactly as that construction validates it, so a
    /// corrupted or foreign-written row fails closed instead of being
    /// returned with silently repaired data:
    /// - links is parsed first (argument evaluation), with full
    ///   `tuple(json.loads(...))` semantics (see links_json);
    /// - a BLOB links value is parsed as JSON bytes, as Python's
    ///   `json.loads(bytes)` does (UTF-8, UTF-16 or UTF-32);
    /// - uid/body/key must be TEXT with valid UTF-8 (invalid UTF-8 is
    ///   the sqlite decode error Python raises; a non-TEXT value
    ///   fails the corresponding Evidence check, as a non-str does);
    /// - effective must be an integer;
    /// - body length, ident bounds and the links list are checked by
    ///   Evidence validation in Python's order.
    ///
    /// One fail-closed deviation: a NULL or empty-BLOB key passes
    /// Python's `if self.key:` check (falsy), but a Rust `String`
    /// key cannot represent it, so it is rejected here. The schema
    /// declares key NOT NULL, so this needs a foreign-written DB.
    ///
    /// `offset` is the column index of `seq` (1 for lexical rows,
    /// which select rank first).
    fn record(name: &str, row: &Row, offset: usize) -> Result<Record> {
        let col = |i: usize| -> Result<&Value> {
            row.values
                .get(offset + i)
                .ok_or_else(|| Error::Sqlite("missing column".into()))
        };
        // tuple(json.loads(links)) is evaluated before Evidence(...).
        let links_value = col(5)?;
        let links_text: String = match links_value {
            Value::Text(_) => links_value.as_text()?.unwrap_or_default().to_string(),
            Value::Blob(bytes) => links_json::decode(bytes)?,
            other => {
                return Err(Error::Type(format!(
                    "the JSON object must be str, bytes or bytearray, not {}",
                    other.python_type_name()
                )))
            }
        };
        let links: Vec<String> = links_json::loads(&links_text)?
            .into_iter()
            .map(Link::into_evidence_string)
            .collect();

        // Non-TEXT uid/body/key become sentinels that fail the same
        // Evidence check a non-str fails in Python, in Python's
        // validation order (id, chat, key, body, effective, links).
        let uid = col(1)?.as_text()?.unwrap_or("");
        let body = col(2)?.as_text()?.unwrap_or("");
        let key = col(3)?.as_text()?.unwrap_or("\0");
        let effective = col(4)?.as_int();
        let seq = col(0)?
            .as_int()
            .ok_or_else(|| Error::Sqlite("invalid seq".into()))?;
        let evidence = Evidence::from_stored(uid, name, body, key, effective, links)?;
        Ok(Record::new(seq, evidence))
    }

    pub(crate) fn put(&mut self, tenant: &str, e: &Evidence) -> Result<i64> {
        let chat_id = self.chat(tenant, e.chat(), true)?.unwrap();
        let old = self.db.query(
            &format!("SELECT {COLS} FROM event WHERE chat=? AND uid=?"),
            &[Param::Int(chat_id), Param::Text(e.id())],
        )?;
        if let Some(row) = old.first() {
            if Self::record(e.chat(), row, 0)?.evidence() != e {
                return Err(Error::Value(
                    "evidence id reused with different data".into(),
                ));
            }
            return row.values[0]
                .as_int()
                .ok_or_else(|| Error::Sqlite("invalid seq".into()));
        }
        let links = links_json::dumps(e.links());
        let seq = self.db.execute(
            "INSERT INTO event(chat,uid,body,key,effective,links) VALUES (?,?,?,?,?,?)",
            &[
                Param::Int(chat_id),
                Param::Text(e.id()),
                Param::Text(e.body()),
                Param::Text(e.key()),
                Param::Int(e.effective()),
                Param::Text(&links),
            ],
        )?;
        if self.grouped {
            if let Some(pending) = &mut self.pending {
                pending
                    .entry(chat_id)
                    .or_default()
                    .push((seq, e.body().to_string()));
                return Ok(seq);
            }
        }
        self.db.execute(
            &format!("INSERT INTO f{chat_id}(rowid,body) VALUES (?,?)"),
            &[Param::Int(seq), Param::Text(e.body())],
        )?;
        Ok(seq)
    }

    pub(crate) fn flush_grouped(&mut self) -> Result<()> {
        if let Some(pending) = self.pending.take() {
            for (chat, rows) in pending {
                for (seq, body) in rows {
                    self.db.execute(
                        &format!("INSERT INTO f{chat}(rowid,body) VALUES (?,?)"),
                        &[Param::Int(seq), Param::Text(&body)],
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn forget(&self, tenant: &str, name: &str) -> Result<()> {
        if let Some(chat_id) = self.chat(tenant, name, false)? {
            self.db.exec_script(&format!("DROP TABLE f{chat_id}"))?;
            self.db
                .execute("DELETE FROM chat WHERE id=?", &[Param::Int(chat_id)])?;
        }
        Ok(())
    }

    pub(crate) fn head(
        &self,
        pair: (i64, &str),
        key: &str,
        q: &Query,
    ) -> Result<Option<Record>> {
        let (chat_id, name) = pair;
        let rows = self.db.query(
            &format!(
                "SELECT {COLS} FROM event WHERE chat=? AND key=? AND effective<=? AND seq<=? \
                 ORDER BY effective DESC,seq DESC LIMIT 1"
            ),
            &[
                Param::Int(chat_id),
                Param::Text(key),
                Param::Int(q.at()),
                Param::Int(q.known()),
            ],
        )?;
        rows.first().map(|r| Self::record(name, r, 0)).transpose()
    }

    /// All recorded versions of one key in one chat, in recorded
    /// (seq) order. Supersession never deletes history.
    pub(crate) fn history(
        &self,
        pair: (i64, &str),
        key: &str,
    ) -> Result<Vec<Record>> {
        let (chat_id, name) = pair;
        let rows = self.db.query(
            &format!(
                "SELECT {COLS} FROM event WHERE chat=? AND key=? ORDER BY seq"
            ),
            &[Param::Int(chat_id), Param::Text(key)],
        )?;
        rows.iter()
            .map(|r| Self::record(name, r, 0))
            .collect()
    }

    pub(crate) fn max_seq(&self, pair: (i64, &str)) -> Result<i64> {
        let (chat_id, _) = pair;
        let rows = self.db.query(
            "SELECT COALESCE(MAX(seq),0) FROM event WHERE chat=?",
            &[Param::Int(chat_id)],
        )?;
        Ok(rows
            .first()
            .and_then(|r| r.values.first())
            .and_then(Value::as_int)
            .unwrap_or(0))
    }

    pub(crate) fn recent(
        &self,
        pair: (i64, &str),
        q: &Query,
    ) -> Result<Vec<(f64, Record)>> {
        self.recent_limit(pair, q, q.policy().seeds())
    }

    pub(crate) fn recent_limit(
        &self,
        pair: (i64, &str),
        q: &Query,
        limit: i64,
    ) -> Result<Vec<(f64, Record)>> {
        let (chat_id, name) = pair;
        let rows = self.db.query(
            &format!(
                "SELECT {COLS} FROM event WHERE chat=? AND effective<=? AND seq<=? \
                 ORDER BY seq DESC LIMIT ?"
            ),
            &[
                Param::Int(chat_id),
                Param::Int(q.at()),
                Param::Int(q.known()),
                Param::Int(limit),
            ],
        )?;
        rows.iter()
            .map(|r| {
                let record = Self::record(name, r, 0)?;
                Ok((-(record.seq() as f64), record))
            })
            .collect()
    }

    pub(crate) fn lexical(
        &self,
        pair: (i64, &str),
        q: &Query,
        expression: &str,
    ) -> Result<Vec<(f64, Record)>> {
        self.lexical_limit(pair, q, expression, q.policy().seeds())
    }

    pub(crate) fn lexical_limit(
        &self,
        pair: (i64, &str),
        q: &Query,
        expression: &str,
        limit: i64,
    ) -> Result<Vec<(f64, Record)>> {
        if expression.is_empty() {
            return Ok(Vec::new());
        }
        let (chat_id, name) = pair;
        let table = format!("f{chat_id}");
        // Also check the indexed text against the canonical event in this snapshot.
        let rows = self.db.query(
            &format!(
                "SELECT rank,seq,uid,event.body,key,effective,links,event.body IS {table}.body \
                 FROM {table} CROSS JOIN event ON event.seq={table}.rowid \
                 WHERE {table} MATCH ? AND event.chat=? AND effective<=? AND seq<=? \
                 ORDER BY rank, seq LIMIT ?"
            ),
            &[
                Param::Text(expression),
                Param::Int(chat_id),
                Param::Int(q.at()),
                Param::Int(q.known()),
                Param::Int(limit),
            ],
        )?;
        rows.iter()
            .map(|r| {
                let rank = r.values[0]
                    .as_f64()
                    .ok_or_else(|| Error::Sqlite("invalid rank".into()))?;
                let record = Self::record(name, r, 1)?;
                if r.values.get(7).and_then(Value::as_int) != Some(1) {
                    return Err(Error::Sqlite("full-text index disagrees with event body".into()));
                }
                Ok((rank, record))
            })
            .collect()
    }
}

pub(crate) fn fts_query(text: &str) -> String {
    fts_words(text)
        .iter()
        .map(|w| format!("\"{w}\""))
        .collect::<Vec<_>>()
        .join(" OR ")
}

#[cfg(test)]
mod tests {
    mod read_contracts;
    use super::*;
    use crate::types::{Mode, SearchPolicy};
    use std::time::{Duration, Instant};

    fn tempdb(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mt-anie-core-test-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("db")
    }

    fn ev(id: &str, body: &str) -> Evidence {
        Evidence::new(id, "a", body, "", 1, vec![]).unwrap()
    }

    #[test]
    fn failed_commit_rolls_back_and_connection_recovers() {
        // Reader holds a SHARED lock; writer's COMMIT cannot upgrade
        // to EXCLUSIVE and fails (busy timeout shortened so the test
        // is fast). The transaction must be rolled back: the same
        // connection stays usable and other writers are unblocked.
        let path = tempdb("commit-fail");
        let mut writer = Storage::open(&path).unwrap();
        writer.db.set_busy_timeout_ms(50).unwrap();
        writer
            .tx(true, |s| s.put("alpha", &ev("seed", "orchard")))
            .unwrap();

        let reader = Connection::open(&path).unwrap();
        reader.exec_script("BEGIN").unwrap();
        reader.query("SELECT seq FROM event", &[]).unwrap();

        let result = writer.tx(true, |s| s.put("alpha", &ev("blocked", "orchard")));
        assert!(
            matches!(&result, Err(Error::Sqlite(m)) if m.contains("locked")),
            "expected locked COMMIT, got {result:?}"
        );

        // Still inside the reader's transaction, the writer connection
        // must not be wedged: a read transaction works, and the
        // rolled-back row is absent.
        let rows = writer
            .tx(false, |s| {
                s.db.query("SELECT uid FROM event ORDER BY seq", &[])
            })
            .unwrap();
        assert_eq!(rows.len(), 1);

        reader.exec_script("ROLLBACK").unwrap();
        drop(reader);

        // After the reader goes away, writes succeed again.
        writer
            .tx(true, |s| s.put("alpha", &ev("blocked", "orchard")))
            .unwrap();
        let rows = writer
            .tx(false, |s| s.db.query("SELECT uid FROM event", &[]))
            .unwrap();
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn connection_pragmas_turn_secure_delete_on() {
        // Start from OFF (overriding Ubuntu's compiled-in SECURE_DELETE
        // default) and prove apply_connection_pragmas flips it ON.
        // Deleting the pragma from the code fails this test here,
        // unlike a byte-absence check, which the default masks.
        let path = tempdb("pragma-flip");
        let db = Connection::open(&path).unwrap();
        db.exec_script("PRAGMA secure_delete=OFF; PRAGMA foreign_keys=OFF; PRAGMA trusted_schema=ON;")
            .unwrap();
        let before = db.query("PRAGMA secure_delete", &[]).unwrap();
        assert_eq!(before[0].values[0].as_int(), Some(0));
        Storage::apply_connection_pragmas(&db).unwrap();
        let after = db.query("PRAGMA secure_delete", &[]).unwrap();
        assert_eq!(after[0].values[0].as_int(), Some(1));
        let trusted = db.query("PRAGMA trusted_schema", &[]).unwrap();
        assert_eq!(trusted[0].values[0].as_int(), Some(0));
        let fk = db.query("PRAGMA foreign_keys", &[]).unwrap();
        assert_eq!(fk[0].values[0].as_int(), Some(1));
    }

    #[test]
    fn fts_secure_delete_config_is_set() {
        // The FTS5 'secure-delete' command persists as a config row;
        // asserting the row proves the command ran. (Byte absence
        // after forget is separately covered by parity, but on its
        // own it cannot distinguish our setting from defaults.)
        let path = tempdb("fts-secure");
        let mut store = Storage::open(&path).unwrap();
        store
            .tx(true, |s| s.put("alpha", &ev("s1", "orchard secret")))
            .unwrap();
        let chat_id = store.chat("alpha", "a", false).unwrap().unwrap();
        let rows = store
            .db
            .query(
                &format!("SELECT v FROM f{chat_id}_config WHERE k='secure-delete'"),
                &[],
            )
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].values[0].as_int(), Some(1));
    }

    #[test]
    fn panic_in_tx_rolls_back_and_propagates() {
        let path = tempdb("tx-panic");
        let mut store = Storage::open(&path).unwrap();
        let result = catch_unwind(AssertUnwindSafe(|| {
            store.tx(true, |s| -> Result<()> {
                s.put("alpha", &ev("x", "orchard"))?;
                panic!("boom");
            })
        }));
        assert!(result.is_err(), "panic must propagate");
        // Rolled back and reusable.
        let rows = store
            .tx(false, |s| s.db.query("SELECT uid FROM event", &[]))
            .unwrap();
        assert_eq!(rows.len(), 0);
        store
            .tx(true, |s| s.put("alpha", &ev("y", "orchard")))
            .unwrap();
    }

    #[test]
    fn busy_timeout_waits_for_writer_lock() {
        // Another connection holds the write lock briefly; with the
        // default 5s busy timeout (Python sqlite3 default) the put
        // waits and succeeds instead of failing immediately.
        let path = tempdb("busy-wait");
        let mut writer = Storage::open(&path).unwrap();
        writer
            .tx(true, |s| s.put("alpha", &ev("seed", "orchard")))
            .unwrap();

        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let holder_path = path.clone();
        let releaser = std::thread::spawn(move || {
            // Connection is !Send (one per thread, as in Python):
            // open the lock-holding connection on its own thread.
            let holder = Connection::open(&holder_path).unwrap();
            holder.exec_script("BEGIN IMMEDIATE").unwrap();
            holder
                .execute("UPDATE event SET body=body WHERE uid='seed'", &[])
                .unwrap();
            ready_tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(300));
            holder.exec_script("COMMIT").unwrap();
        });
        ready_rx.recv().unwrap();
        let start = Instant::now();
        writer
            .tx(true, |s| s.put("alpha", &ev("waited", "orchard")))
            .unwrap();
        let elapsed = start.elapsed();
        releaser.join().unwrap();
        assert!(
            elapsed >= Duration::from_millis(250),
            "put should have waited for the lock, took {elapsed:?}"
        );
    }

    /// Put one good record, corrupt it with raw SQL, then read it back
    /// through head/recent/lexical: every path must error (or, for
    /// the object-links case, return the Python-valid record).
    fn corrupt_and_read(update: &str) -> Result<Vec<Record>> {
        let path = tempdb("corrupt");
        let mut store = Storage::open(&path).unwrap();
        let e = Evidence::new("r1", "a", "orchard tree", "k1", 1, vec![]).unwrap();
        store.tx(true, |s| s.put("alpha", &e)).unwrap();
        store.db.exec_script(update).unwrap();
        let q = Query::new(
            "orchard",
            i64::MAX / 2,
            i64::MAX,
            vec![],
            SearchPolicy::new(Mode::Bm25, 320, 12, 2).unwrap(),
        )
        .unwrap();
        let chat_id = store.chat("alpha", "a", false).unwrap().unwrap();
        let recent = store.recent((chat_id, "a"), &q)?;
        Ok(recent.into_iter().map(|(_, r)| r).collect())
    }

    #[test]
    fn corrupt_rows_fail_closed() {
        for (label, update) in [
            ("links garbage", "UPDATE event SET links='garbage'"),
            ("links trailing", "UPDATE event SET links='[\"a\"] x'"),
            ("links number", "UPDATE event SET links='123'"),
            ("links null literal", "UPDATE event SET links='null'"),
            ("links non-string", "UPDATE event SET links='[1]'"),
            ("links too many", "UPDATE event SET links='[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\"]'"),
            ("body blob", "UPDATE event SET body=X'68656c6c6f'"),
            ("body invalid utf8", "UPDATE event SET body=CAST(X'ff' AS TEXT)"),
            ("body too long", &format!("UPDATE event SET body='{}'", "x".repeat(16385))),
            ("body empty", "UPDATE event SET body=''"),
            ("uid blob", "UPDATE event SET uid=X'7231'"),
            ("uid invalid utf8", "UPDATE event SET uid=CAST(X'ff' AS TEXT)"),
            ("uid too long", &format!("UPDATE event SET uid='{}'", "x".repeat(129))),
            ("key blob", "UPDATE event SET key=X'6b'"),
            ("effective real", "UPDATE event SET effective=1.5"),
            // Note: effective='abc' (TEXT) is filtered out by the
            // effective<=? comparison itself (TEXT > INTEGER in
            // SQLite ordering) in Python too, returning no rows
            // rather than erroring; not a fail-open case.
        ] {
            let result = corrupt_and_read(update);
            assert!(result.is_err(), "{label}: expected error, got {result:?}");
        }
    }

    #[test]
    fn object_and_string_links_match_python_tuple_semantics() {
        // tuple(json.loads('{"a":1}')) == ('a',): a valid record whose
        // link 'a' is simply unresolved in graph closure.
        let records = corrupt_and_read("UPDATE event SET links='{\"a\":1}'").unwrap();
        assert_eq!(records[0].evidence().links(), ["a"]);
        let records = corrupt_and_read("UPDATE event SET links='\"ab\"'").unwrap();
        assert_eq!(records[0].evidence().links(), ["a", "b"]);
        // BLOB links: Python json.loads(bytes) parses it.
        let records =
            corrupt_and_read("UPDATE event SET links=X'5b2261225d'").unwrap();
        assert_eq!(records[0].evidence().links(), ["a"]);
    }
}

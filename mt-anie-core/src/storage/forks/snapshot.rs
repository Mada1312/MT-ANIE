//! Isolated branch read. Copy the approved chat only, preserving original
//! sequence gaps and derived edges, then replay staged changes. This trades
//! read time and memory for small, restartable deltas and no parent writes.
use super::{invalid, links_json, Fork, Param, Storage, COLS};
use crate::reconstruct::Reconstruction;
use crate::{Query, Record, Result, SearchResult};
use std::path::Path;

impl Fork {
    fn copy_event(&self, s: &Storage, view: &Storage, chat: i64, r: &Record) -> Result<()> {
        let e = r.evidence();
        let links = links_json::dumps(e.links());
        view.db.execute(
            "INSERT INTO event(seq,chat,uid,body,key,effective,links) VALUES(?,?,?,?,?,?,?)",
            &[Param::Int(r.seq()), Param::Int(chat), Param::Text(e.id()), Param::Text(e.body()),
              Param::Text(e.key()), Param::Int(e.effective()), Param::Text(&links)],
        )?;
        view.db.execute(
            &format!("INSERT INTO f{chat}(rowid,body) VALUES(?,?)"),
            &[Param::Int(r.seq()), Param::Text(e.body())],
        )?;
        // Never backfill legacy evidence merely because someone opened a fork.
        for edge in s.db.query(
            "SELECT target,reason,ordinal FROM anie_link WHERE source=? ORDER BY ordinal LIMIT 9",
            &[Param::Int(r.seq())],
        )? {
            let v = edge.values;
            view.db.execute(
                "INSERT INTO anie_link(source,target,reason,ordinal) VALUES(?,?,?,?)",
                &[Param::Int(r.seq()), Param::Int(v[0].as_int().ok_or_else(invalid)?),
                  Param::Text(v[1].as_text()?.ok_or_else(invalid)?),
                  Param::Int(v[2].as_int().ok_or_else(invalid)?)],
            )?;
        }
        Ok(())
    }

    pub(crate) fn search(&self, s: &Storage, q: &Query) -> Result<SearchResult> {
        let mut view = Storage::open(Path::new(":memory:"))?;
        view.tx(true, |view| {
            let chat = view.chat(&self.tenant, &self.chat, true)?.ok_or_else(invalid)?;
            let mut cursor = 0;
            while cursor < self.base {
                let rows = s.db.query(
                    &format!("SELECT {COLS} FROM event WHERE chat=? AND seq>? AND seq<=? \
                              ORDER BY seq LIMIT 64"),
                    &[Param::Int(self.parent), Param::Int(cursor), Param::Int(self.base)],
                )?;
                if rows.is_empty() {
                    return Err(invalid());
                }
                for row in rows {
                    let record = Storage::record(&self.chat, &row, 0)?;
                    self.copy_event(s, view, chat, &record)?;
                    cursor = record.seq();
                }
            }
            for edit in self.edits(s)? {
                if view.put(&self.tenant, edit.evidence())? != self.sequence(edit.seq())? {
                    return Err(invalid());
                }
            }
            Reconstruction::new(view, vec![(chat, self.chat.clone())], q).run()
        })
    }
}

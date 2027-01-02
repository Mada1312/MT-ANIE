//! Conflict detection and application run under the same BEGIN IMMEDIATE.
use super::{invalid, Fork, Param, Storage, COLS};
use crate::{Evidence, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictReason {
    Id,
    Key,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkConflict {
    pub staged_id: String,
    pub reason: ConflictReason,
    /// A parent event witnessing the conflict, not a branch-local sequence.
    pub parent_seq: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MergeOutcome {
    /// Parent sequence numbers in staged order, including idempotent retries.
    Merged(Vec<i64>),
    /// Nothing applied. The branch is still available for inspection.
    Conflicts(Vec<ForkConflict>),
}

impl Fork {
    fn conflicts(&self, s: &Storage, e: &Evidence, out: &mut Vec<ForkConflict>) -> Result<()> {
        let by_id = s.db.query(
            &format!("SELECT {COLS} FROM event WHERE chat=? AND uid=?"),
            &[Param::Int(self.parent), Param::Text(e.id())],
        )?;
        if let Some(row) = by_id.first() {
            let parent = Storage::record(&self.chat, row, 0)?;
            if parent.evidence() != e {
                out.push(ForkConflict {
                    staged_id: e.id().into(), reason: ConflictReason::Id, parent_seq: parent.seq(),
                });
            }
        }
        if !e.key().is_empty() {
            // Even a late, backdated correction counts as a concurrent edit.
            let by_key = s.db.query(
                "SELECT seq FROM event WHERE chat=? AND key=? AND seq>? AND uid<>? \
                 ORDER BY effective DESC,seq DESC LIMIT 1",
                &[Param::Int(self.parent), Param::Text(e.key()), Param::Int(self.base), Param::Text(e.id())],
            )?;
            if let Some(row) = by_key.first() {
                out.push(ForkConflict {
                    staged_id: e.id().into(), reason: ConflictReason::Key,
                    parent_seq: row.values[0].as_int().ok_or_else(invalid)?,
                });
            }
        }
        Ok(())
    }

    pub(crate) fn merge(&self, s: &mut Storage) -> Result<MergeOutcome> {
        let edits = self.edits(s)?;
        let mut conflicts = Vec::new();
        for edit in &edits {
            self.conflicts(s, edit.evidence(), &mut conflicts)?;
        }
        if !conflicts.is_empty() {
            return Ok(MergeOutcome::Conflicts(conflicts));
        }
        let ids = edits.iter().map(|r| s.put(&self.tenant, r.evidence())).collect::<Result<Vec<_>>>()?;
        self.remove(s)?;
        Ok(MergeOutcome::Merged(ids))
    }
}

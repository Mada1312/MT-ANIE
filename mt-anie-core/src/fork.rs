//! Process-local memory fork: an overlay of new evidence on top of
//! a base `Memory`, for trying a branch of facts before committing
//! them. Nothing reaches the base store until `merge`; `discard`
//! drops the overlay. Merge never silently overwrites a key whose
//! base history advanced after the fork point: such entries are
//! reported as conflicts and skipped.

use crate::attention::score_pool;
use crate::memory::Memory;
use crate::types::{Access, Error, Evidence, Query, Record, Result, SearchResult};

pub struct ForkMemory {
    base: Memory,
    overlay: Vec<Evidence>,
    fork_point: i64,
}

impl ForkMemory {
    pub(crate) fn new(base: Memory, fork_point: i64) -> Self {
        Self {
            base,
            overlay: Vec::new(),
            fork_point,
        }
    }

    pub fn put(&mut self, access: &Access, evidence: &Evidence) -> Result<()> {
        self.put_batch(access, std::slice::from_ref(evidence))
    }

    pub fn put_batch(&mut self, access: &Access, entries: &[Evidence]) -> Result<()> {
        if entries.is_empty() || self.overlay.len() + entries.len() > 2048 {
            return Err(Error::Value("invalid bounded batch".into()));
        }
        if entries
            .iter()
            .any(|e| !access.write().iter().any(|c| c == e.chat()))
        {
            return Err(Error::Permission("conversation not writable".into()));
        }
        self.overlay.extend(entries.iter().cloned());
        Ok(())
    }

    /// Search base + overlay. Overlay records rank by the same
    /// attention score; an overlay record with the same id as a
    /// base record replaces it in the result. The base store is
    /// not modified.
    pub fn search(&mut self, access: &Access, query: &Query) -> Result<SearchResult> {
        let base = self.base.search(access, query)?;
        let overlay_records: Vec<Record> = self
            .overlay
            .iter()
            .enumerate()
            .filter(|(_, e)| access.read().iter().any(|c| c == e.chat()))
            .map(|(i, e)| Record::new(i64::MAX / 2 + i as i64, e.clone()))
            .collect();
        let scores = score_pool(query, &overlay_records);
        let mut merged: Vec<(f64, Record)> = base
            .records()
            .iter()
            .map(|r| (0.0, r.clone()))
            .collect();
        for (record, score) in overlay_records.into_iter().zip(scores) {
            if score.matched_terms().is_empty() {
                continue;
            }
            merged.retain(|(_, r)| r.evidence().id() != record.evidence().id());
            merged.push((score.total(), record));
        }
        merged.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.1.seq().cmp(&a.1.seq()))
        });
        let records: Vec<Record> = merged.into_iter().map(|(_, r)| r).collect();
        let state = if records.is_empty() {
            "insufficient"
        } else {
            "evidence_available"
        };
        Ok(SearchResult::new(records, state.into(), base.units()))
    }

    /// Apply the overlay to the base store. Entries whose key
    /// gained a newer base version after the fork point are
    /// skipped and their ids returned as conflicts.
    pub fn merge(mut self, access: &Access) -> Result<(Memory, Vec<String>)> {
        let mut conflicts = Vec::new();
        let mut apply: Vec<Evidence> = Vec::new();
        for entry in &self.overlay {
            let conflict = if entry.key().is_empty() {
                false
            } else {
                self.base
                    .history(access, entry.chat(), entry.key())?
                    .iter()
                    .any(|r| r.seq() > self.fork_point)
            };
            if conflict {
                conflicts.push(entry.id().to_string());
            } else {
                apply.push(entry.clone());
            }
        }
        if !apply.is_empty() {
            self.base.put_batch(access, &apply)?;
        }
        Ok((self.base, conflicts))
    }

    /// Drop the overlay; the base store is untouched.
    pub fn discard(self) -> Memory {
        self.base
    }
}

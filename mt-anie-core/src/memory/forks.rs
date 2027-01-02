//! Public branch operations. Handle validation and use share one transaction.
use super::{Access, Evidence, Memory, Query, Result, SearchResult, Storage};
use crate::{Fork, MergeOutcome};

impl Memory {
    /// Create a named, persistent fork of one readable and writable chat.
    pub fn fork(&mut self, a: &Access, chat: &str, name: &str) -> Result<Fork> {
        self.store.tx(true, |s| Fork::load(s, a, chat, name, true))
    }

    /// Reacquire the latest handle, including after a process restart.
    pub fn open_fork(&mut self, a: &Access, chat: &str, name: &str) -> Result<Fork> {
        self.store.tx(false, |s| Fork::load(s, a, chat, name, false))
    }

    fn with_fork<T>(
        &mut self, a: &Access, f: &Fork, write: bool,
        op: impl FnOnce(&mut Storage) -> Result<T>,
    ) -> Result<T> {
        self.store.tx(write, |s| {
            f.check(s, a)?;
            op(s)
        })
    }

    /// Stage a write, returning a branch-local sequence. Update the caller's
    /// revision only after the SQLite commit succeeds.
    pub fn put_fork(&mut self, a: &Access, f: &mut Fork, e: &Evidence) -> Result<i64> {
        let (seq, revision) = self.with_fork(a, f, true, |s| f.append(s, e))?;
        f.revision = revision;
        Ok(seq)
    }

    /// Search the fork's chat only. Materializes a transient SQLite snapshot.
    pub fn search_fork(&mut self, a: &Access, f: &Fork, q: &Query) -> Result<SearchResult> {
        self.with_fork(a, f, false, |s| f.search(s, q))
    }

    /// Apply all staged records or return conflicts and retain the fork.
    pub fn merge_fork(&mut self, a: &Access, f: &Fork) -> Result<MergeOutcome> {
        self.with_fork(a, f, true, |s| f.merge(s))
    }

    /// Remove only this generation and its staged records.
    pub fn discard_fork(&mut self, a: &Access, f: &Fork) -> Result<()> {
        self.with_fork(a, f, true, |s| f.remove(s))
    }
}

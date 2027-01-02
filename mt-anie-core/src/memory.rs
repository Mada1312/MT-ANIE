//! Mirrors reference-python/mt_anie/memory.py, grouped.py and query_limits.py.
//! Python subclassing becomes composition: GroupedMemory wraps the
//! same core with the same observable behavior.

use crate::reconstruct::Reconstruction;
use crate::storage::Storage;
use crate::types::{Access, Error, Evidence, Query, Result, SearchResult};
use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::time::{Duration, Instant};

/// MT-ANIE V1 memory. one trusted Store object/SQLite connection per thread.
pub struct Memory {
    store: Storage,
}

impl Memory {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            store: Storage::open(path)?,
        })
    }

    /// Override the SQLite busy timeout (default 5000 ms, matching
    /// Python sqlite3's default connect timeout). Exposed for tests
    /// and operational tuning; the Python core has no equivalent
    /// knob after connect.
    #[doc(hidden)]
    pub fn set_busy_timeout_ms(&mut self, ms: i32) -> Result<()> {
        self.store.db.set_busy_timeout_ms(ms)
    }

    pub fn put(&mut self, access: &Access, evidence: &Evidence) -> Result<i64> {
        Ok(self.put_batch(access, std::slice::from_ref(evidence))?[0])
    }

    pub fn put_batch(&mut self, access: &Access, entries: &[Evidence]) -> Result<Vec<i64>> {
        if entries.is_empty() || entries.len() > 2048 {
            return Err(Error::Value("invalid bounded batch".into()));
        }
        if entries.iter().any(|e| !access.write().iter().any(|c| c == e.chat())) {
            return Err(Error::Permission("conversation not writable".into()));
        }
        let tenant = access.tenant().to_string();
        self.store
            .tx(true, |store| entries.iter().map(|e| store.put(&tenant, e)).collect())
    }

    pub fn search(&mut self, access: &Access, query: &Query) -> Result<SearchResult> {
        let tenant = access.tenant().to_string();
        let read = access.read().to_vec();
        self.store.tx(false, |store| {
            let mut seen: Vec<String> = Vec::new();
            let mut chats: Vec<(i64, String)> = Vec::new();
            for name in &read {
                if seen.contains(name) {
                    continue;
                }
                seen.push(name.clone());
                if let Some(id) = store.chat(&tenant, name, false)? {
                    chats.push((id, name.clone()));
                }
            }
            Reconstruction::new(store, chats, query).run()
        })
    }

    /// All recorded versions of `key` in `conversation`, in
    /// recorded order. History is never deleted by supersession;
    /// combine with `Query::as_of` for bitemporal reads.
    pub fn history(
        &mut self,
        access: &Access,
        conversation: &str,
        key: &str,
    ) -> Result<Vec<crate::types::Record>> {
        if !access.read().iter().any(|c| c == conversation) {
            return Err(Error::Permission("conversation not readable".into()));
        }
        let tenant = access.tenant().to_string();
        let name = conversation.to_string();
        let key = key.to_string();
        self.store.tx(false, |store| {
            match store.chat(&tenant, &name, false)? {
                Some(id) => store.history((id, &name), &key),
                None => Ok(Vec::new()),
            }
        })
    }

    /// Rank with attention, then fuse with an external ranking
    /// (for example RAG results) via Reciprocal Rank Fusion.
    pub fn search_fused(
        &mut self,
        access: &Access,
        query: &Query,
        external_ids: &[&str],
    ) -> Result<Vec<crate::fusion::FusedHit>> {
        let result = self.search(access, query)?;
        let own: Vec<&str> = result.ids();
        Ok(crate::fusion::rrf_fuse(
            &[&own, external_ids],
            crate::fusion::RRF_DEFAULT_K,
        ))
    }

    /// Fork this memory into a process-local overlay branch.
    pub fn fork(mut self, access: &Access) -> Result<crate::fork::ForkMemory> {
        let tenant = access.tenant().to_string();
        let read = access.read().to_vec();
        let fork_point = self.store.tx(false, |store| {
            let mut point = 0i64;
            for name in &read {
                if let Some(id) = store.chat(&tenant, name, false)? {
                    point = point.max(store.max_seq((id, name))?);
                }
            }
            Ok(point)
        })?;
        Ok(crate::fork::ForkMemory::new(self, fork_point))
    }

    pub fn forget(&mut self, access: &Access, conversation: &str) -> Result<()> {
        if !access.write().iter().any(|c| c == conversation) {
            return Err(Error::Permission("conversation not writable".into()));
        }
        let tenant = access.tenant().to_string();
        let name = conversation.to_string();
        self.store.tx(true, |store| store.forget(&tenant, &name))
    }

    /// Cooperative scan deadline / cancellation, mirroring
    /// query_limits.LimitedMemory.search: no partial result on stop.
    ///
    /// If the cancellation predicate panics, the panic is caught
    /// inside the C progress handler (unwinding across the FFI
    /// boundary would abort the process), the query is stopped, the
    /// handler is uninstalled, and the panic is then resumed in the
    /// caller. The Memory remains usable afterwards.
    pub fn search_limited(
        &mut self,
        access: &Access,
        query: &Query,
        deadline: Option<Instant>,
        cancelled: Option<&dyn Fn() -> bool>,
    ) -> Result<SearchResult> {
        struct State<'a> {
            deadline: Option<Instant>,
            cancelled: Option<&'a dyn Fn() -> bool>,
            stopped: bool,
            busy_start: Instant,
            busy_timeout: Duration,
            panic: Option<Box<dyn Any + Send>>,
        }
        impl State<'_> {
            fn halt(&mut self) -> bool {
                if self.stopped {
                    return false; // permit transaction cleanup after interrupt
                }
                let deadline_hit = self
                    .deadline
                    .map(|d| Instant::now() >= d)
                    .unwrap_or(false);
                if deadline_hit {
                    self.stopped = true;
                    return true;
                }
                let cancelled_hit = match self.cancelled {
                    Some(predicate) => {
                        match catch_unwind(AssertUnwindSafe(predicate)) {
                            Ok(hit) => hit,
                            Err(payload) => {
                                self.panic = Some(payload);
                                true // treat a panicking predicate as stop
                            }
                        }
                    }
                    None => false,
                };
                self.stopped = cancelled_hit;
                self.stopped
            }
            fn resume_panic(&mut self) {
                if let Some(payload) = self.panic.take() {
                    resume_unwind(payload);
                }
            }
        }
        extern "C" fn handler(arg: *mut c_void) -> i32 {
            // halt() catches predicate panics itself; nothing unwinds
            // across this C boundary.
            let state = unsafe { &mut *(arg as *mut State) };
            state.halt() as i32
        }

        // The VM progress callback is not invoked while SQLite waits
        // for a file lock. Use the same stop predicate during that wait.
        extern "C" fn busy(arg: *mut c_void, attempts: i32) -> i32 {
            let state = unsafe { &mut *(arg as *mut State) };
            if attempts == 0 {
                state.busy_start = Instant::now();
            }
            if state.stopped || state.halt() {
                return 0;
            }
            let remaining = state.busy_timeout.saturating_sub(state.busy_start.elapsed());
            if remaining.is_zero() {
                return 0;
            }
            std::thread::sleep(remaining.min(Duration::from_millis(2)));
            1
        }

        let mut state = State {
            busy_start: Instant::now(),
            busy_timeout: self.store.db.busy_timeout(),
            deadline,
            cancelled,
            stopped: false,
            panic: None,
        };
        if state.halt() {
            state.resume_panic();
            return Err(Error::QueryStopped);
        }
        // SAFETY: `state` outlives the installed handler; the handler
        // is uninstalled below on every path, including panic.
        unsafe {
            let arg = &mut state as *mut _ as *mut c_void;
            self.store.db.set_busy_handler(busy, arg)?;
            self.store.db.set_progress_handler(512, Some(handler), arg);
        }
        let result = catch_unwind(AssertUnwindSafe(|| self.search(access, query)));
        // SAFETY: uninstalling; no handler argument is dereferenced after.
        unsafe {
            self.store
                .db
                .set_progress_handler(0, None, std::ptr::null_mut());
        }
        self.store.db.restore_busy_timeout()?;
        state.resume_panic();
        match result {
            Ok(Ok(r)) => {
                if state.stopped || state.halt() {
                    state.resume_panic();
                    Err(Error::QueryStopped)
                } else {
                    Ok(r)
                }
            }
            Ok(Err(Error::Sqlite(_))) if state.stopped => {
                Err(Error::QueryStopped)
            }
            Ok(Err(e)) => Err(e),
            Err(payload) => resume_unwind(payload),
        }
    }
}

/// Experimental FTS physical write grouping without changing canonical order.
pub struct GroupedMemory {
    inner: Memory,
}

impl GroupedMemory {
    pub fn open(path: &Path) -> Result<Self> {
        let mut inner = Memory::open(path)?;
        inner.store.grouped = true;
        Ok(Self { inner })
    }

    pub fn put_batch(&mut self, access: &Access, entries: &[Evidence]) -> Result<Vec<i64>> {
        if entries.is_empty() || entries.len() > 2048 {
            return Err(Error::Value("invalid bounded batch".into()));
        }
        if entries.iter().any(|e| !access.write().iter().any(|c| c == e.chat())) {
            return Err(Error::Permission("conversation not writable".into()));
        }
        let tenant = access.tenant().to_string();
        self.inner.store.pending = Some(HashMap::new());
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.inner.store.tx(true, |store| {
                let seqs: Result<Vec<i64>> =
                    entries.iter().map(|e| store.put(&tenant, e)).collect();
                let seqs = seqs?;
                store.flush_grouped()?;
                Ok(seqs)
            })
        }));
        self.inner.store.pending = None;
        match result {
            Ok(r) => r,
            Err(payload) => resume_unwind(payload),
        }
    }

    pub fn search(&mut self, access: &Access, query: &Query) -> Result<SearchResult> {
        self.inner.search(access, query)
    }

    pub fn forget(&mut self, access: &Access, conversation: &str) -> Result<()> {
        self.inner.forget(access, conversation)
    }
}

#[cfg(test)]
mod tests {
    mod limits;
    use super::*;
    use crate::types::SearchPolicy;
    use std::cell::Cell;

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

    fn acl() -> Access {
        Access::new("alpha", vec!["a".into()], vec!["a".into()]).unwrap()
    }

    fn query(text: &str) -> Query {
        Query::new(text, i64::MAX / 2, i64::MAX, vec![], SearchPolicy::default()).unwrap()
    }

    #[test]
    fn panicking_cancel_predicate_propagates_and_memory_recovers() {
        let mut m = Memory::open(&tempdb("cancel-panic")).unwrap();
        let entries: Vec<Evidence> = (0..600)
            .map(|i| {
                Evidence::new(&i.to_string(), "a", "orchard tree seed", "", 1, vec![])
                    .unwrap()
            })
            .collect();
        m.put_batch(&acl(), &entries).unwrap();

        // Panic on the second predicate call: the first happens
        // before the handler is installed, the second inside the C
        // progress handler. It must surface as a panic in this
        // thread, not abort the process.
        let calls = Cell::new(0);
        let predicate = || {
            calls.set(calls.get() + 1);
            if calls.get() >= 2 {
                panic!("cancel predicate boom");
            }
            false
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            m.search_limited(&acl(), &query("orchard"), None, Some(&predicate))
        }));
        let payload = result.expect_err("panic must propagate to caller");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"cancel predicate boom")
        );

        // Handler uninstalled, transaction rolled back, reusable.
        let r = m.search(&acl(), &query("orchard")).unwrap();
        assert_eq!(r.state(), "evidence_available");
        assert!(!r.ids().is_empty());
    }

    #[test]
    fn panicking_cancel_predicate_before_search() {
        let mut m = Memory::open(&tempdb("cancel-panic-early")).unwrap();
        let predicate = || -> bool { panic!("early boom") };
        let result = catch_unwind(AssertUnwindSafe(|| {
            m.search_limited(&acl(), &query("orchard"), None, Some(&predicate))
        }));
        assert!(result.is_err());
        let r = m.search(&acl(), &query("orchard")).unwrap();
        assert_eq!(r.state(), "insufficient");
    }
}

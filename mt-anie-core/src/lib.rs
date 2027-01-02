//! MT-ANIE memory core, rewritten in Rust from the reference Python core
//! (see reference-python/). Behavior-compatible experimental candidate;
//! it does not yet replace the reference implementation.
//!
//! The public API is the crate root: `Memory`, `GroupedMemory`, the
//! validating contract types, and `sqlite_version`. Internal modules
//! (storage, sqlite FFI, JSON, reconstruction) are crate-private so
//! invariants cannot be bypassed from outside.

mod attention;
mod links_json;
mod memory;
mod reconstruct;
mod sqlite;
mod storage;
mod types;
mod unicode_tables;

pub use attention::AttentionScore;
pub use memory::{GroupedMemory, Memory};
pub use sqlite::sqlite_version;
pub use storage::derived::{DerivedLink, LinkReason};
pub use storage::forks::{ConflictReason, Fork, ForkConflict, MergeOutcome};
pub use types::{
    Access, Error, Evidence, Mode, Query, Record, Result, SearchPolicy, SearchResult,
};

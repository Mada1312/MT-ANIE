//! Integration tests for the confirmed core defects (C1-C8), through
//! the public API. Corruption and lock-holding use a python3
//! subprocess against the database file, as a foreign writer would;
//! internal unit tests in storage.rs/memory.rs cover the same paths
//! without a subprocess.
//!
//! Private-field validation (C5) is structural: fields of Access,
//! Evidence, SearchPolicy, Query, Record and SearchResult are not
//! accessible here, and Record/SearchResult have no public
//! constructor, so the only way to obtain values is the validating
//! constructors and search. This file compiling against accessors
//! only is the evidence.

use mt_anie_core::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn tempdb(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mt-anie-core-itest-{tag}-{}-{:?}",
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

fn ev(id: &str, body: &str) -> Evidence {
    Evidence::new(id, "a", body, "", 1, vec![]).unwrap()
}

/// Run SQL against the DB file from Python, as a foreign writer.
fn python_sql(path: &Path, sql: &str) {
    let script = "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); c.execute(sys.argv[2]); c.commit(); c.close()";
    let status = std::process::Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .arg(sql)
        .status()
        .expect("python3 available");
    assert!(status.success(), "python_sql failed: {sql}");
}

#[test]
fn sqlite_version_is_reported() {
    let v = sqlite_version();
    assert!(
        v.chars().next().is_some_and(|c| c.is_ascii_digit()) && v.contains('.'),
        "unexpected sqlite version {v:?}"
    );
}

#[test]
fn vocalised_arabic_matches_python_cost_and_fts() {
    // Python cost of 'مُدَّةُ الِاحْتِفَاظِ' is 18 (harakat are not \w).
    let e = ev("v", "مُدَّةُ الِاحْتِفَاظِ");
    assert_eq!(e.cost(), 18);

    // fts_words('مُدَّة') == ['م', 'د', 'ة'], so the OR query matches a
    // document containing only the token د.
    let mut m = Memory::open(&tempdb("vocalised")).unwrap();
    m.put(&acl(), &ev("only-dal", "د")).unwrap();
    let r = m.search(&acl(), &query("مُدَّة")).unwrap();
    assert_eq!(r.ids(), ["only-dal"]);
}

#[test]
fn object_links_are_python_valid_and_unresolved_in_graph() {
    // tuple(json.loads('{"a":1}')) == ('a',): valid links, link 'a'
    // unresolved, so graph search returns nothing (Python behavior),
    // while bm25 returns the record with links ["a"].
    let path = tempdb("object-links");
    {
        let mut m = Memory::open(&path).unwrap();
        m.put(&acl(), &ev("r1", "orchard tree")).unwrap();
    }
    python_sql(&path, "UPDATE event SET links='{\"a\":1}'");
    let mut m = Memory::open(&path).unwrap();
    let graph = m.search(&acl(), &query("orchard")).unwrap();
    assert_eq!(graph.state(), "insufficient");
    assert!(graph.ids().is_empty());

    let bm25 = Query::new(
        "orchard",
        i64::MAX / 2,
        i64::MAX,
        vec![],
        SearchPolicy::new(Mode::Bm25, 320, 12, 2).unwrap(),
    )
    .unwrap();
    let r = m.search(&acl(), &bm25).unwrap();
    assert_eq!(r.ids(), ["r1"]);
    assert_eq!(r.records()[0].evidence().links(), ["a"]);
}

#[test]
fn corrupt_rows_error_instead_of_returning_repaired_data() {
    for (label, update) in [
        ("links garbage", "UPDATE event SET links='garbage'"),
        ("links scalar", "UPDATE event SET links='123'"),
        ("body blob", "UPDATE event SET body=X'68656c6c6f'"),
        ("body invalid utf8", "UPDATE event SET body=CAST(X'ff' AS TEXT)"),
        ("effective real", "UPDATE event SET effective=1.5"),
    ] {
        let path = tempdb("corrupt");
        {
            let mut m = Memory::open(&path).unwrap();
            m.put(&acl(), &ev("r1", "orchard tree")).unwrap();
        }
        python_sql(&path, update);
        let mut m = Memory::open(&path).unwrap();
        let result = m.search(&acl(), &query("orchard"));
        assert!(result.is_err(), "{label}: expected error, got {result:?}");
    }
}

#[test]
fn accessors_expose_validated_values() {
    let policy = SearchPolicy::new(Mode::Graph, 320, 12, 2).unwrap();
    assert_eq!(policy.seeds(), 12);
    assert!(SearchPolicy::new(Mode::Graph, 320, -1, 2).is_err());
    assert!(SearchPolicy::new(Mode::Graph, 320, 65, 2).is_err());

    let mut m = Memory::open(&tempdb("accessors")).unwrap();
    m.put(&acl(), &ev("r1", "orchard tree")).unwrap();
    let r = m.search(&acl(), &query("orchard")).unwrap();
    assert_eq!(r.state(), "evidence_available");
    assert!(r.units() > 0);
    let record = &r.records()[0];
    assert!(record.seq() >= 1);
    assert_eq!(record.evidence().id(), "r1");
    assert_eq!(record.evidence().chat(), "a");
    assert_eq!(record.evidence().body(), "orchard tree");
    assert_eq!(record.cost(), 3);
}

/// Spawn a Python process that takes a lock, signals readiness via a
/// file, holds it for `hold_ms`, then releases. Returns the child.
fn python_lock_holder(path: &Path, ready: &Path, sql: &str, hold_ms: u64) -> std::process::Child {
    let script = "import sqlite3,sys,time,pathlib; \
        c=sqlite3.connect(sys.argv[1], isolation_level=None); \
        c.execute(sys.argv[3]); \
        list(c.execute('SELECT seq FROM event')); \
        pathlib.Path(sys.argv[2]).write_text('ready'); \
        time.sleep(int(sys.argv[4])/1000); \
        c.execute('ROLLBACK'); c.close()";
    std::process::Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .arg(ready)
        .arg(sql)
        .arg(hold_ms.to_string())
        .spawn()
        .expect("python3 available")
}

fn wait_ready(ready: &Path) {
    let start = Instant::now();
    while !ready.exists() {
        assert!(start.elapsed() < Duration::from_secs(10), "lock holder never ready");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn busy_timeout_waits_for_other_writer() {
    let path = tempdb("busy");
    let mut m = Memory::open(&path).unwrap();
    m.put(&acl(), &ev("seed", "orchard")).unwrap();
    let ready = path.with_extension("ready");
    let mut holder = python_lock_holder(&path, &ready, "BEGIN IMMEDIATE", 400);
    wait_ready(&ready);
    let start = Instant::now();
    // Default busy timeout is 5000ms (Python sqlite3 default): this
    // waits for the holder instead of failing with "database is locked".
    m.put(&acl(), &ev("waited", "orchard")).unwrap();
    let elapsed = start.elapsed();
    holder.wait().unwrap();
    assert!(
        elapsed >= Duration::from_millis(250),
        "put should have waited, took {elapsed:?}"
    );
}

#[test]
fn failed_commit_recovers_and_unblocks_writers() {
    let path = tempdb("commit-fail");
    let mut m = Memory::open(&path).unwrap();
    m.put(&acl(), &ev("seed", "orchard")).unwrap();
    m.set_busy_timeout_ms(50).unwrap();
    let ready = path.with_extension("ready");
    // Reader holds SHARED; our COMMIT cannot upgrade and fails.
    let mut holder = python_lock_holder(&path, &ready, "BEGIN", 600);
    wait_ready(&ready);
    let result = m.put(&acl(), &ev("blocked", "orchard"));
    assert!(
        matches!(&result, Err(Error::Sqlite(msg)) if msg.contains("locked")),
        "expected locked COMMIT, got {result:?}"
    );
    // Connection not wedged: search works, rolled-back row absent.
    let r = m.search(&acl(), &query("orchard")).unwrap();
    assert_eq!(r.ids(), ["seed"]);
    holder.wait().unwrap();
    // Writers unblocked after the reader leaves.
    m.set_busy_timeout_ms(5000).unwrap();
    m.put(&acl(), &ev("blocked", "orchard")).unwrap();
    let r = m.search(&acl(), &query("orchard")).unwrap();
    assert_eq!(r.ids().len(), 2);
}

#[test]
fn panicking_cancel_predicate_does_not_abort() {
    let mut m = Memory::open(&tempdb("cancel-panic")).unwrap();
    let entries: Vec<Evidence> = (0..600)
        .map(|i| ev(&i.to_string(), "orchard tree seed"))
        .collect();
    m.put_batch(&acl(), &entries).unwrap();
    let calls = std::cell::Cell::new(0);
    let predicate = || {
        calls.set(calls.get() + 1);
        if calls.get() >= 2 {
            panic!("cancel boom");
        }
        false
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        m.search_limited(&acl(), &query("orchard"), None, Some(&predicate))
    }));
    assert!(result.is_err(), "panic must propagate, not abort");
    let r = m.search(&acl(), &query("orchard")).unwrap();
    assert_eq!(r.state(), "evidence_available");
}

#[test]
fn statement_cache_survives_forget_and_recreate() {
    // DROP/CREATE of the per-chat FTS table must not leave stale
    // cached statements behind.
    let mut m = Memory::open(&tempdb("cache-ddl")).unwrap();
    m.put(&acl(), &ev("r1", "orchard tree")).unwrap();
    assert_eq!(m.search(&acl(), &query("orchard")).unwrap().ids(), ["r1"]);
    m.forget(&acl(), "a").unwrap();
    m.put(&acl(), &ev("r2", "banana split")).unwrap();
    assert_eq!(m.search(&acl(), &query("banana")).unwrap().ids(), ["r2"]);
    assert!(m.search(&acl(), &query("orchard")).unwrap().ids().is_empty());
    // Repeated inserts/searches reuse cached statements correctly.
    for i in 0..50 {
        m.put(&acl(), &ev(&format!("x{i}"), "orchard tree")).unwrap();
    }
    assert!(!m.search(&acl(), &query("orchard")).unwrap().ids().is_empty());
}

#[test]
fn grouped_memory_enforces_write_permission() {
    // Mutation guard: deleting the write-permission check inside
    // GroupedMemory::put_batch (it duplicates Memory's check) must
    // fail here. A read-only access writing to a chat it cannot
    // write is refused, and a mixed batch writes nothing at all.
    let path = tempdb("grouped-perm");
    let mut g = GroupedMemory::open(&path).unwrap();
    let no_write = Access::new("alpha", vec!["a".into(), "b".into()], vec![]).unwrap();
    let err = g
        .put_batch(&no_write, &[ev("g1", "orchard")])
        .expect_err("write to non-writable chat must be refused");
    assert!(matches!(err, mt_anie_core::Error::Permission(_)), "got {err:?}");

    let read_only = Access::new("alpha", vec!["a".into(), "b".into()], vec!["a".into()]).unwrap();
    // Evidence addressed to chat "b" specifically.
    let ev_b = Evidence::new("g2", "b", "orchard", "", 1, vec![]).unwrap();
    let err = g
        .put_batch(&read_only, &[ev_b])
        .expect_err("write to chat b without write access must be refused");
    assert!(matches!(err, mt_anie_core::Error::Permission(_)), "got {err:?}");

    // Mixed batch: one writable, one not -> refused as a whole, and
    // the writable entry must not have been stored.
    let ev_a = ev("g3", "orchard writable");
    let ev_b2 = Evidence::new("g4", "b", "orchard", "", 1, vec![]).unwrap();
    assert!(g.put_batch(&read_only, &[ev_a, ev_b2]).is_err());
    let r = g.search(&read_only, &query("orchard")).unwrap();
    assert!(r.ids().is_empty(), "mixed batch leaked rows: {:?}", r.ids());

    // The same write with permission succeeds (check is not a blanket ban).
    let writer = acl();
    g.put_batch(&writer, &[ev("g5", "orchard")]).unwrap();
    let r = g.search(&writer, &query("orchard")).unwrap();
    assert_eq!(r.ids(), ["g5"]);
}

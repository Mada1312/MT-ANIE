//! Process restart, ACLs, snapshot identity and all-or-nothing merge.
use mt_anie_core::*;
use std::path::{Path, PathBuf};
use std::process::Command;

fn path() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("anie-fork-{}-{:?}",
        std::process::id(), std::thread::current().id()));
    std::fs::create_dir(&dir).unwrap();
    dir.join("memory.db")
}

fn acl() -> Access {
    Access::new("tenant", vec!["a".into(), "b".into()], vec!["a".into(), "b".into()]).unwrap()
}

fn ev(id: &str, body: &str, key: &str) -> Evidence {
    Evidence::new(id, "a", body, key, 3, vec![]).unwrap()
}

fn query(known: i64) -> Query {
    Query::new("", 10, known, vec![], SearchPolicy::new(Mode::Recent, 10_000, 20, 0).unwrap()).unwrap()
}

#[test]
fn restart_and_merge() {
    let a = acl();
    if let Some(db) = std::env::var_os("ANIE_FORK_TEST_DB") {
        let mut m = Memory::open(Path::new(&db)).unwrap();
        let branch = m.open_fork(&a, "a", "قرار").unwrap();
        assert_eq!(m.search_fork(&a, &branch, &query(99)).unwrap().ids(), ["next", "base"]);
        assert!(matches!(m.merge_fork(&a, &branch).unwrap(), MergeOutcome::Merged(ids) if ids == [2]));
        return;
    }
    let db = path();
    {
        let mut m = Memory::open(&db).unwrap();
        m.put(&a, &ev("base", "temporary", "rule")).unwrap();
        let mut branch = m.fork(&a, "a", "قرار").unwrap();
        m.put_fork(&a, &mut branch, &ev("next", "permanent", "rule")).unwrap();
        assert_eq!(m.search(&a, &query(99)).unwrap().ids(), ["base"]);
    }
    let status = Command::new(std::env::current_exe().unwrap()).args(["--exact", "restart_and_merge"])
        .env("ANIE_FORK_TEST_DB", &db).status().unwrap();
    assert!(status.success());
    let mut m = Memory::open(&db).unwrap();
    assert!(m.open_fork(&a, "a", "قرار").is_err());
    assert_eq!(m.search(&a, &Query::simple("permanent").unwrap()).unwrap().ids(), ["next"]);
}

#[test]
fn conflict_set_survives_reopen_and_no_unrelated_edit_leaks() {
    let db = path();
    let mut parent = Memory::open(&db).unwrap();
    let a = acl();
    parent.put(&a, &ev("old", "wait", "status")).unwrap();
    let mut f = parent.fork(&a, "a", "trial").unwrap();
    for row in [ev("free", "clean", ""), ev("fork", "go", "status"), ev("same", "ours", "")] {
        parent.put_fork(&a, &mut f, &row).unwrap();
    }
    let mut second = Memory::open(&db).unwrap();
    let backdated = Evidence::new("live", "a", "stop", "status", 1, vec![]).unwrap();
    second.put_batch(&a, &[backdated, ev("same", "theirs", "")]).unwrap();
    let outcome = parent.merge_fork(&a, &f).unwrap();
    let MergeOutcome::Conflicts(conflicts) = outcome else { panic!("expected conflicts") };
    assert_eq!(conflicts.len(), 2);
    assert_eq!(conflicts[0].reason, ConflictReason::Key);
    assert_eq!(conflicts[0].staged_id, "fork");
    assert_eq!(conflicts[0].parent_seq, 2);
    assert_eq!(conflicts[1].reason, ConflictReason::Id);
    assert_eq!(conflicts[1].staged_id, "same");
    assert_eq!(second.search(&a, &query(99)).unwrap().ids(), ["same", "live", "old"]);
    let reopened = second.open_fork(&a, "a", "trial").unwrap();
    let r = second.search_fork(&a, &reopened, &query(99)).unwrap();
    assert_eq!(r.ids(), ["same", "fork", "free", "old"]);
    assert_eq!(r.records()[0].evidence().body(), "ours");
    second.discard_fork(&a, &reopened).unwrap();
    assert!(parent.merge_fork(&a, &f).is_err());
}

#[test]
fn snapshot_keeps_global_gaps_and_merges_disjoint_parent_changes() {
    let a = acl();
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let other = Evidence::new("hidden", "b", "different", "code", 3, vec![]).unwrap();
    m.put_batch(&a, &[ev("first", "answer", "code"), other, ev("then", "beacon code", "")]).unwrap();
    let mut f = m.fork(&a, "a", "draft").unwrap();
    assert_eq!(f.base(), 3);
    m.put(&a, &ev("outside", "newer", "else")).unwrap();
    let addition = ev("inside", "orchard code", "note");
    for _ in 0..2 {
        assert_eq!(m.put_fork(&a, &mut f, &addition).unwrap(), 4);
    }
    assert!(m.put_fork(&a, &mut f, &ev("inside", "changed", "")).is_err());
    assert_eq!(m.search_fork(&a, &f, &query(2)).unwrap().ids(), ["first"]);
    assert_eq!(m.search_fork(&a, &f, &query(3)).unwrap().ids(), ["then", "first"]);
    for (text, want) in [("orchard", "inside"), ("beacon", "then")] {
        let q = Query::new(text, 10, 4, vec![], SearchPolicy::new(Mode::Linked, 200, 1, 2).unwrap()).unwrap();
        assert_eq!(m.search_fork(&a, &f, &q).unwrap().ids(), [want, "first"]);
    }
    assert_eq!(m.merge_fork(&a, &f).unwrap(), MergeOutcome::Merged(vec![5]));
    assert_eq!(m.search(&a, &query(99)).unwrap().ids(), ["inside", "outside", "then", "hidden", "first"]);
}

#[test]
fn stale_handles_cannot_destroy_another_writers_changes_or_a_reused_name() {
    let a = acl();
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let mut f = m.fork(&a, "a", "trial").unwrap();
    let old = m.open_fork(&a, "a", "trial").unwrap();
    assert!(m.fork(&a, "a", "trial").is_err());
    m.put_fork(&a, &mut f, &ev("staged", "body", "")).unwrap();
    assert!(m.discard_fork(&a, &old).is_err());
    assert!(m.merge_fork(&a, &old).is_err());
    m.discard_fork(&a, &f).unwrap();
    let next = m.fork(&a, "a", "trial").unwrap();
    assert!(m.discard_fork(&a, &old).is_err());
    m.forget(&a, "a").unwrap();
    assert!(m.open_fork(&a, "a", "trial").is_err());
    assert!(m.merge_fork(&a, &next).is_err());
}

#[test]
fn losing_either_grant_or_switching_tenants_denies_every_branch_operation() {
    let a = acl();
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let mut f = m.fork(&a, "a", "trial").unwrap();
    let wrong = Evidence::new("wrong", "b", "text", "", 1, vec![]).unwrap();
    assert!(m.put_fork(&a, &mut f, &wrong).is_err());
    for denied in [
        Access::new("tenant", vec![], vec!["a".into()]).unwrap(),
        Access::new("tenant", vec!["a".into()], vec![]).unwrap(),
        Access::new("other", vec!["a".into()], vec!["a".into()]).unwrap(),
    ] {
        assert!(m.open_fork(&denied, "a", "trial").is_err());
        assert!(m.put_fork(&denied, &mut f, &ev("x", "t", "")).is_err());
        assert!(m.search_fork(&denied, &f, &query(99)).is_err());
        assert!(m.merge_fork(&denied, &f).is_err());
        assert!(m.discard_fork(&denied, &f).is_err());
    }
    assert!(m.search_fork(&a, &f, &query(99)).unwrap().ids().is_empty());
}

fn sql(path: &Path, script: &str) {
    let ok = Command::new("python3").args(["-c",
        "import sqlite3,sys; sqlite3.connect(sys.argv[1]).executescript(sys.argv[2])"])
        .arg(path).arg(script).status().unwrap();
    assert!(ok.success());
}

#[test]
fn later_write_failure_rolls_back_fts_events_and_branch_removal() {
    let db = path();
    let a = acl();
    let mut m = Memory::open(&db).unwrap();
    let mut f = m.fork(&a, "a", "trial").unwrap();
    m.put_fork(&a, &mut f, &ev("x", "orchard", "key")).unwrap();
    m.put_fork(&a, &mut f, &ev("y", "cedar key", "")).unwrap();
    sql(&db, "CREATE TRIGGER abort_y BEFORE INSERT ON event WHEN new.uid='y'
        BEGIN SELECT RAISE(ABORT,'stop'); END;");
    assert!(m.merge_fork(&a, &f).is_err());
    assert!(m.search(&a, &query(99)).unwrap().ids().is_empty());
    assert!(m.search(&a, &Query::simple("orchard").unwrap()).unwrap().ids().is_empty());
    sql(&db, "DROP TRIGGER abort_y;");
    assert_eq!(m.merge_fork(&a, &f).unwrap(), MergeOutcome::Merged(vec![1, 2]));
    assert_eq!(m.derived_links(&a, "a", 2, &query(99)).unwrap().len(), 2);
}

#[test]
fn old_rows_are_not_silently_reindexed_in_a_fork() {
    let db = path();
    let a = acl();
    let mut m = Memory::open(&db).unwrap();
    m.put_batch(&a, &[ev("a", "archive", "key"), ev("b", "orchard key", "")]).unwrap();
    drop(m);
    sql(&db, "DROP TABLE anie_link;");
    let mut m = Memory::open(&db).unwrap();
    let q = Query::new("orchard", 12, 99, vec![], SearchPolicy::new(Mode::Linked, 200, 1, 2).unwrap()).unwrap();
    let f = m.fork(&a, "a", "old").unwrap();
    let parent = m.search(&a, &q).unwrap();
    assert_eq!(parent.ids(), ["b"]);
    assert_eq!(m.search_fork(&a, &f, &q).unwrap(), parent);
}

#[test]
fn malformed_future_cut_cannot_hide_parent_conflicts_after_restart() {
    let db = path();
    let a = acl();
    let mut m = Memory::open(&db).unwrap();
    m.put(&a, &ev("old", "old", "policy")).unwrap();
    let mut f = m.fork(&a, "a", "branch").unwrap();
    m.put_fork(&a, &mut f, &ev("child", "edit", "policy")).unwrap();
    m.put(&a, &ev("live", "changed", "policy")).unwrap();
    drop(m);
    sql(&db, "UPDATE anie_fork SET base=999");
    let mut m = Memory::open(&db).unwrap();
    assert!(m.open_fork(&a, "a", "branch").is_err());
    assert_eq!(m.search(&a, &query(99)).unwrap().ids(), ["live", "old"]);
}

#[test]
fn branch_sequence_space_is_local_even_when_other_chats_have_later_writes() {
    let a = acl();
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    m.put(&a, &ev("one", "first", "policy")).unwrap();
    let other = Evidence::new("two", "b", "hidden", "", 2, vec![]).unwrap();
    m.put(&a, &other).unwrap();
    let mut f = m.fork(&a, "a", "local").unwrap();
    assert_eq!(f.base(), 1);
    let e = ev("three", "proposed", "policy");
    assert_eq!(m.put_fork(&a, &mut f, &e).unwrap(), 2);
    assert_eq!(m.search_fork(&a, &f, &query(2)).unwrap().ids(), ["three", "one"]);
    assert_eq!(m.put(&a, &e).unwrap(), 3);
    assert_eq!(m.merge_fork(&a, &f).unwrap(), MergeOutcome::Merged(vec![3]));
}

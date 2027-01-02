use super::*;

#[test]
fn oversized_integer_in_object_value_is_not_discarded() {
    for (digits, valid) in [(4300, true), (4301, false)] {
        let sql = format!(
            r#"UPDATE event SET links='{{"k":-{}}}'"#,
            "1".repeat(digits)
        );
        assert_eq!(corrupt_and_read(&sql).is_ok(), valid, "digits={digits}");
    }
}

#[test]
fn json_blob_encodings_match_python() {
    for hex in [
        "efbbbf5b22d985f09090b7225d",
        "fffe5b002200450601d837dc22005d00",
        "005b00220645d801dc370022005d",
        "0000feff0000005b000000220000064500010437000000220000005d",
        "5b000000220000004506000037040100220000005d000000",
    ] {
        let records = corrupt_and_read(&format!("UPDATE event SET links=X'{hex}'")).unwrap();
        assert_eq!(records[0].evidence().links(), &["م𐐷"]);
    }
    for invalid in [
        "fffe5b00220000d822005d00",
        "fffe5b0022",
        "0000005b0000002200110000000000220000005d",
    ] {
        assert!(corrupt_and_read(&format!("UPDATE event SET links=X'{invalid}'")).is_err());
    }
}

#[test]
fn corruption_errors_propagate_from_all_read_paths() {
    let mut s = Storage::open(&tempdb("read-paths")).unwrap();
    let ev = Evidence::new("r", "a", "orchard", "k", 1, vec![]).unwrap();
    s.tx(true, |s| s.put("alpha", &ev)).unwrap();
    let id = s.chat("alpha", "a", false).unwrap().unwrap();
    let q = Query::new("orchard", 10, 10, vec![], SearchPolicy::default()).unwrap();
    s.db.exec_script("UPDATE event SET links='[1]'").unwrap();
    assert!(s.head((id, "a"), "k", &q).is_err());
    assert!(s.recent((id, "a"), &q).is_err());
    assert!(s.lexical((id, "a"), &q, "orchard").is_err());
    assert!(s.tx(true, |s| s.put("alpha", &ev)).is_err());
}

#[test]
fn stale_full_text_matches_never_supply_unrelated_evidence() {
    let mut s = Storage::open(&tempdb("stale-full-text")).unwrap();
    s.tx(true, |s| s.put("alpha", &ev("r1", "orchard")))
        .unwrap();
    let id = s.chat("alpha", "a", false).unwrap().unwrap();
    let q = Query::new("orchard", 10, 10, vec![], SearchPolicy::default()).unwrap();
    assert_eq!(s.lexical((id, "a"), &q, "orchard").unwrap().len(), 1);
    s.db.exec_script("UPDATE event SET body='completely unrelated'")
        .unwrap();
    assert!(matches!(
        s.lexical((id, "a"), &q, "orchard"),
        Err(Error::Sqlite(_))
    ));
    s.db.exec_script("UPDATE event SET body='orchard'").unwrap();
    assert_eq!(s.lexical((id, "a"), &q, "orchard").unwrap().len(), 1);
}

#[test]
fn fresh_writes_persist_reasons_without_mutating_the_event() {
    let path = tempdb("derived");
    let mut s = Storage::open(&path).unwrap();
    let first = Evidence::new("a1", "a", "روان", "team", 1, vec![]).unwrap();
    let old = Evidence::new("a2", "a", "old", "policy", 2, vec![]).unwrap();
    let new = Evidence::new("a3", "a", "team team", "policy", 3, vec![]).unwrap();
    for e in [&first, &old, &new, &new] {
        s.tx(true, |s| s.put("alpha", e)).unwrap();
    }
    drop(s);
    let s = Storage::open(&path).unwrap();
    let edges = s.db.query("SELECT reason,target FROM anie_link WHERE source=3 ORDER BY reason", &[])
        .expect("persisted write-time link index");
    let got: Vec<_> = edges.iter().map(|r| (r.values[0].as_text().unwrap().unwrap(),
        r.values[1].as_int().unwrap())).collect();
    assert_eq!(got, [("conversation", 2), ("key", 1), ("supersedes", 2)]);
    let q = Query::new("", 9, 9, vec![], SearchPolicy::default()).unwrap();
    assert_eq!(s.head((1, "a"), "policy", &q).unwrap().unwrap().evidence(), &new);
    s.forget("alpha", "a").unwrap();
    assert!(s.db.query("SELECT 1 FROM anie_link", &[]).unwrap().is_empty());
}

#[test]
fn durable_fork_namespace_is_separate_and_forget_cascades() {
    let path = tempdb("fork-tables");
    let mut s = Storage::open(&path).unwrap();
    s.tx(true, |s| s.put("alpha", &ev("start", "parent"))).unwrap();
    s.db.exec_script(
        "INSERT INTO anie_fork(chat,name,base) VALUES(1,'trial',1);
         INSERT INTO anie_stage(branch,ordinal,uid,body,key,effective,links)
         VALUES(1,1,'new','proposed','k',2,'[]');"
    ).expect("durable staged namespace");
    drop(s);
    let mut s = Storage::open(&path).unwrap();
    assert_eq!(s.db.query("SELECT 1 FROM anie_stage", &[]).unwrap().len(), 1);
    assert_eq!(s.db.query("SELECT 1 FROM event", &[]).unwrap().len(), 1);
    s.tx(true, |s| s.forget("alpha", "a")).unwrap();
    for table in ["anie_stage", "anie_fork"] {
        assert!(s.db.query(&format!("SELECT 1 FROM {table}"), &[]).unwrap().is_empty());
    }
}

#[test]
fn derived_lookup_does_not_walk_prior_events_in_the_chat() {
    let s = Storage::open(&tempdb("bounded-derived-read")).unwrap();
    let chat = s.chat("alpha", "a", true).unwrap().unwrap();
    s.db.exec_script(
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<4096)
         INSERT INTO event(seq,chat,uid,body,key,effective,links)
         SELECT i,1,'r'||i,'text','k'||i,1,'[]' FROM n;
         INSERT INTO anie_link SELECT seq,seq-1,'conversation',0 FROM event WHERE seq>1;",
    ).unwrap();
    extern "C" fn stop(_: *mut std::ffi::c_void) -> i32 { 1 }
    let q = Query::new("", 1, 4096, vec![], SearchPolicy::default()).unwrap();
    // No pointer is dereferenced or retained and stop cannot panic. Bound
    // SQLite VM instructions, avoiding hardware-specific timing assertions.
    unsafe { s.db.set_progress_handler(5000, Some(stop), std::ptr::null_mut()) };
    let result = s.derived((chat, "a"), 4096, &q);
    unsafe { s.db.set_progress_handler(0, None, std::ptr::null_mut()) };
    assert_eq!(result.unwrap()[0].target.seq(), 4095);
}

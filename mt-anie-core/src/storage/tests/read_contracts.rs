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

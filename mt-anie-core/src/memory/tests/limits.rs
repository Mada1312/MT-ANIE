use super::*;

#[test]
fn expired_deadline_short_circuits_predicate() {
    let mut m = Memory::open(&tempdb("expired")).unwrap();
    let r = m.search_limited(
        &acl(),
        &query("x"),
        Some(Instant::now()),
        Some(&|| panic!("already expired")),
    );
    assert!(matches!(r, Err(Error::QueryStopped)));
}

#[test]
fn search_deadline_and_cancel_interrupt_lock_wait_and_restore_timeout() {
    use std::time::Duration;
    let path = tempdb("busy-scan");
    let mut m = Memory::open(&path).unwrap();
    m.set_busy_timeout_ms(900).unwrap();
    m.put(
        &acl(),
        &Evidence::new("e", "a", "apple", "", 0, vec![]).unwrap(),
    )
    .unwrap();
    let writer = crate::sqlite::Connection::open(&path).unwrap();
    writer.exec_script("BEGIN EXCLUSIVE").unwrap();
    for by_cancel in [false, true] {
        let start = Instant::now();
        let stop = start + Duration::from_millis(60);
        let predicate = || by_cancel && Instant::now() >= stop;
        let deadline = (!by_cancel).then_some(stop);
        let result = m.search_limited(&acl(), &query("apple"), deadline, Some(&predicate));
        assert!(matches!(result, Err(Error::QueryStopped)), "{result:?}");
        assert!(start.elapsed() < Duration::from_millis(450));
    }
    writer.exec_script("ROLLBACK").unwrap();
    let rows = m.store.db.query("PRAGMA busy_timeout", &[]).unwrap();
    assert_eq!(rows[0].values[0].as_int(), Some(900));
    assert_eq!(m.search(&acl(), &query("apple")).unwrap().ids(), ["e"]);
}

//! Write-time evidence relationships and bounded retrieval.
use mt_anie_core::*;
use std::path::Path;

fn acl(tenant: &str) -> Access {
    Access::new(tenant, vec!["a".into()], vec!["a".into(), "b".into()]).unwrap()
}

fn event(id: &str, body: &str, key: &str, effective: i64) -> Evidence {
    Evidence::new(id, "a", body, key, effective, vec![]).unwrap()
}

fn query(text: &str, hops: i64, at: i64, known: i64) -> Query {
    let mode = Mode::parse("linked").expect("opt-in linked retrieval");
    Query::new(text, at, known, vec![], SearchPolicy::new(mode, 400, 1, hops).unwrap()).unwrap()
}

#[test]
fn two_hops_follow_only_the_current_local_head() {
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let a = acl("tenant");
    let seed = event("src", "منارة maps to routeX", "system", 3);
    let rows = [
        event("old", "ليلى", "فريق", 1),
        event("hop", "handled by [[فريق]]", "routeX", 2),
        seed.clone(),
        event("now", "نور", "فريق", 5),
    ];
    let seq = m.put_batch(&a, &rows).unwrap();
    let result = m.search(&a, &query("منارة", 2, 6, 99)).unwrap();
    assert_eq!(result.ids(), ["src", "hop", "now"]);
    assert_eq!(result.records()[0].evidence(), &seed);
    assert_eq!(result.scores().len(), 3);
    assert_eq!(m.search(&a, &query("منارة", 1, 6, 99)).unwrap().ids(), ["src", "hop"]);
    assert_eq!(m.search(&a, &query("منارة", 0, 6, 99)).unwrap().ids(), ["src"]);
    for q in [query("منارة", 2, 4, 99), query("منارة", 2, 6, seq[2])] {
        assert_eq!(m.search(&a, &q).unwrap().ids(), ["src", "hop", "old"]);
    }
}

#[test]
fn declared_cycles_terminate_and_budget_does_not_expand() {
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let a = acl("tenant");
    let first = Evidence::new("start", "a", "quartz", "x", 1, vec!["y".into()]).unwrap();
    let next = Evidence::new("finish", "a", "silver", "y", 1, vec!["x".into()]).unwrap();
    m.put_batch(&a, &[first, next]).unwrap();
    let q = query("quartz", 8, 2, 99);
    assert_eq!(m.search(&a, &q).unwrap().ids(), ["start", "finish"]);
    let narrow = Query::new("quartz", 2, 99, vec![],
        SearchPolicy::new(q.policy().mode(), 2, 1, 8).unwrap()).unwrap();
    let result = m.search(&a, &narrow).unwrap();
    assert_eq!(result.ids(), ["start"]);
    assert_eq!(result.units(), 2);
}

#[test]
fn adjacency_partial_tokens_and_foreign_keys_do_not_supply_answers() {
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let a = acl("alpha");
    m.put(&acl("beta"), &event("tenant", "elsewhere", "remote", 1)).unwrap();
    let hidden = Evidence::new("hidden", "b", "invisible", "remote", 1, vec![]).unwrap();
    m.put_batch(&a, &[hidden, event("last", "other", "code", 1),
        event("src", "beacon remote codeX", "", 2)]).unwrap();
    assert_eq!(m.search(&a, &query("beacon", 4, 3, 99)).unwrap().ids(), ["src"]);
}

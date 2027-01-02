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

#[test]
fn inferred_keys_stay_local_and_ambiguous_heads_are_skipped() {
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let a = acl("alpha");
    let other = Evidence::new("b1", "b", "right", "owner", 2, vec![]).unwrap();
    m.put_batch(&a, &[event("a1", "left", "owner", 1),
        event("src", "beacon owner", "", 2), other]).unwrap();
    let both = Access::new("alpha", vec!["a".into(), "b".into()], vec![]).unwrap();
    let q = query("beacon", 2, 9, 9);
    assert_eq!(m.search(&both, &q).unwrap().ids(), ["src"]);
    assert_eq!(m.search(&a, &q).unwrap().ids(), ["src", "a1"]);
}

#[test]
fn explanations_respect_grants_time_and_batch_rollback() {
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let a = acl("alpha");
    let old = event("old", "past", "policy", 1);
    let new = event("new", "fresh", "policy", 8);
    let late = event("late", "middle", "policy", 4);
    let ids = m.put_batch(&a, &[old, new, late]).unwrap();
    let q = query("", 1, 5, 3);
    let links = m.derived_links(&a, "a", ids[2], &q).unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].reason, LinkReason::Supersedes);
    assert_eq!(links[0].target.seq(), ids[0]);
    assert!(m.derived_links(&a, "a", ids[2], &query("", 1, 9, 2)).unwrap().is_empty());
    assert!(m.derived_links(&acl("other"), "a", ids[2], &q).unwrap().is_empty());
    assert!(matches!(m.derived_links(&a, "b", ids[2], &q), Err(Error::Permission(_))));
    assert!(m.put_batch(&a, &[event("x", "policy", "", 9), event("x", "different", "", 9)]).is_err());
    let seq = m.put(&a, &event("y", "unrelated", "", 9)).unwrap();
    let edges = m.derived_links(&a, "a", seq, &query("", 1, 10, 99)).unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].reason, LinkReason::Conversation);
}

#[test]
fn grouped_writes_bound_key_mentions_and_preserve_declared_links() {
    let mut m = GroupedMemory::open(Path::new(":memory:")).unwrap();
    let a = acl("alpha");
    let mut rows: Vec<_> = (0..10).map(|i| {
        let k = format!("k{i}");
        event(&k, "ordinary", &k, 1)
    }).collect();
    let e = Evidence::new("s", "a", "quartz k0 k1 k2 k3 k4 k5 k6 k7 k8", "root", 2,
        vec!["k9".into()]).unwrap();
    rows.push(e.clone());
    let ids = m.put_batch(&a, &rows).unwrap();
    let links = m.derived_links(&a, "a", ids[10], &query("", 0, 4, 99)).unwrap();
    assert_eq!(links.iter().filter(|l| l.reason == LinkReason::Key).count(), 6);
    let r = m.search(&a, &query("quartz", 1, 4, 99)).unwrap();
    assert_eq!(r.ids(), ["s", "k9", "k0", "k1", "k2", "k3", "k4", "k5"]);
    assert_eq!(r.records()[0].evidence(), &e);
}

#[test]
fn a_pre_admitted_intermediate_is_traversed_once_without_double_charging() {
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let a = acl("alpha");
    m.put_batch(&a, &[
        event("end", "answer", "endkey", 1),
        event("middle", "endkey", "midkey", 2),
        event("start", "beacon midkey", "", 3),
    ]).unwrap();
    let q = Query::new("beacon", 10, 99, vec!["midkey".into()],
        SearchPolicy::new(Mode::Linked, 7, 1, 2).unwrap()).unwrap();
    let result = m.search(&a, &q).unwrap();
    assert_eq!(result.ids(), ["middle", "start", "end"]);
    assert_eq!(result.units(), 7);
}

#[test]
fn unmatched_openers_preserve_the_last_key_in_a_maximum_length_body() {
    let mut m = Memory::open(Path::new(":memory:")).unwrap();
    let a = acl("alpha");
    let body = format!("{}team", "[".repeat(16380));
    let started = std::time::Instant::now();
    m.put(&a, &event("owner", "archive", "team", 1)).unwrap();
    let seq = m.put(&a, &event("source", &body, "", 2)).unwrap();
    println!("bracket_probe_us={}", started.elapsed().as_micros());
    let links = m.derived_links(&a, "a", seq, &query("", 1, 4, 9)).unwrap();
    assert!(links.iter().any(|l| l.reason == LinkReason::Key && l.target.seq() == 1));
}

//! Phase-two capabilities built our way in Rust: spreading
//! activation over declared links, bitemporal as_of/history, RRF
//! fusion with external rankings, and process-local fork/merge.

use mt_anie_core::*;
use std::path::PathBuf;

const AT: i64 = 1_700_000_000;

fn tempdb(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mt-anie-phase2-{tag}-{}-{:?}",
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

fn query(text: &str, mode: Mode) -> Query {
    Query::new(
        text,
        AT,
        i64::MAX,
        vec![],
        SearchPolicy::new(mode, 100_000, 12, 2).unwrap(),
    )
    .unwrap()
}

fn ev(id: &str, body: &str, key: &str, effective: i64, links: &[&str]) -> Evidence {
    Evidence::new(
        id,
        "a",
        body,
        key,
        effective,
        links.iter().map(|s| s.to_string()).collect(),
    )
    .unwrap()
}

/// Hard bridge set: the bridge memory shares no query term with the
/// question, so lexical ranking alone cannot surface it; only the
/// declared link from the matching memory can.
fn hard_bridge() -> Vec<Evidence> {
    vec![
        ev("h1a", "المورد الرئيسي للسكر هو شركة النور", "sugar-supplier", AT - 100, &["company-nour"]),
        ev("h1b", "شركة النور في مدينة نصر بجوار السوق", "company-nour", AT - 100, &[]),
        ev("h2a", "مدير فرع الاسكندرية هو الاستاذ كريم", "branch-manager", AT - 100, &["person-karim"]),
        ev("h2b", "كريم يصل المكتب في الثامنة صباحا", "person-karim", AT - 100, &[]),
        ev("h3a", "the main coffee supplier is Nile Trading", "coffee-supplier", AT - 100, &["nile"]),
        ev("h3b", "Nile Trading operates from October city", "nile", AT - 100, &[]),
        ev("h4a", "عميل مشروع الجاردينيا هو شركة الافق", "gardenia-client", AT - 100, &["ofoq"]),
        ev("h4b", "الافق تستلم البضاعة من البوابة الخلفية", "ofoq", AT - 100, &[]),
        ev("h5a", "محاسب الشركة الجديد اسمه سامح", "accountant", AT - 100, &["sameh"]),
        ev("h5b", "سامح يجلس بجوار غرفة الاجتماعات", "sameh", AT - 100, &[]),
        ev("h6a", "the zone seven captain is Omar", "zone-captain", AT - 100, &["omar"]),
        ev("h6b", "Omar starts his shift at dawn", "omar", AT - 100, &[]),
        ev("hd1", "السكر والقهوة في المخزن", "", AT - 100, &[]),
        ev("hd2", "عنوان المكتب في وسط البلد", "", AT - 100, &[]),
        ev("hd3", "warehouse door repaired yesterday", "", AT - 100, &[]),
    ]
}

#[test]
fn spreading_activation_surfaces_bridge_memories() {
    let cases: &[(&str, &str, &str)] = &[
        ("عنوان مورد السكر", "h1a", "h1b"),
        ("هاتف مدير فرع الاسكندرية", "h2a", "h2b"),
        ("coffee supplier warehouse", "h3a", "h3b"),
        ("موعد تسليم عميل الجاردينيا", "h4a", "h4b"),
        ("محاسب الشركة يراجع الفواتير", "h5a", "h5b"),
        ("captain motorcycle plate", "h6a", "h6b"),
    ];
    for mode in [Mode::Attention, Mode::Spreading] {
        let mut m = Memory::open(&tempdb(&format!("hard-{mode:?}"))).unwrap();
        m.put_batch(&acl(), &hard_bridge()).unwrap();
        let mut both = 0usize;
        for (text, first, second) in cases {
            let result = m.search(&acl(), &query(text, mode)).unwrap();
            let top5: Vec<&str> = result.ids().into_iter().take(5).collect();
            if top5.contains(first) && top5.contains(second) {
                both += 1;
            } else {
                println!("hard bridge miss {mode:?} q={text:?} got={top5:?}");
            }
        }
        println!("hard bridge {mode:?}: both-ends@5 = {both}/{}", cases.len());
        if mode == Mode::Spreading {
            assert_eq!(both, cases.len(), "spreading must surface every bridge");
        }
    }
    // Activation is explainable in the returned scores.
    let mut m = Memory::open(&tempdb("hard-scores")).unwrap();
    m.put_batch(&acl(), &hard_bridge()).unwrap();
    let result = m
        .search(&acl(), &query("عنوان مورد السكر", Mode::Spreading))
        .unwrap();
    let bridge = result
        .records()
        .iter()
        .zip(result.scores())
        .find(|(r, _)| r.evidence().id() == "h1b")
        .expect("bridge record returned");
    assert!(bridge.1.activation() > 0.0);
}

#[test]
fn bitemporal_as_of_and_history_keep_every_version() {
    let mut m = Memory::open(&tempdb("bitemporal")).unwrap();
    let v1 = ev("p1", "سعر السكر خمسون", "sugar-price", 100, &[]);
    let v2 = ev("p2", "سعر السكر ستون", "sugar-price", 200, &[]);
    let seq1 = m.put(&acl(), &v1).unwrap();
    let _seq2 = m.put(&acl(), &v2).unwrap();

    // History: both versions, recorded order, nothing deleted.
    let history = m.history(&acl(), "a", "sugar-price").unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0].evidence().id(), "p1");
    assert_eq!(history[1].evidence().id(), "p2");

    // Valid-time axis: as of t=150 the old price was current.
    let policy = SearchPolicy::new(Mode::Temporal, 100_000, 12, 0).unwrap();
    let q = Query::as_of("سعر السكر", 150, i64::MAX, vec![], policy).unwrap();
    assert_eq!(q.valid_at(), 150);
    let result = m.search(&acl(), &q).unwrap();
    assert!(result.ids().contains(&"p1"));

    // Recorded axis: as recorded up to seq1, v2 did not exist yet
    // even when asking about a later valid time.
    let q = Query::as_of("سعر السكر", 300, seq1, vec![], policy).unwrap();
    assert_eq!(q.recorded_seq(), seq1);
    let result = m.search(&acl(), &q).unwrap();
    assert!(result.ids().contains(&"p1"));
    assert!(!result.ids().contains(&"p2"));
}

#[test]
fn rrf_fusion_combines_memory_and_external_rankings() {
    let mut m = Memory::open(&tempdb("fusion")).unwrap();
    m.put_batch(&acl(), &hard_bridge()).unwrap();
    let q = query("مورد السكر", Mode::Attention);
    let fused = m
        .search_fused(&acl(), &q, &["external-doc", "h1a"])
        .unwrap();
    assert!(!fused.is_empty());
    let h1a = fused.iter().find(|h| h.id() == "h1a").unwrap();
    assert_eq!(h1a.sources(), &[0, 1], "agreement across both rankings");
    assert!(fused.iter().any(|h| h.id() == "external-doc"));
    // Deterministic: same inputs, same fused order.
    let again = m
        .search_fused(&acl(), &q, &["external-doc", "h1a"])
        .unwrap();
    assert_eq!(fused, again);
}

#[test]
fn fork_isolation_merge_conflict_and_discard() {
    let mut m = Memory::open(&tempdb("fork")).unwrap();
    m.put(&acl(), &ev("base1", "قرار السعر خمسون", "price", AT - 100, &[]))
        .unwrap();

    // Fork, write in the branch, base stays unchanged until merge.
    let mut fork = m.fork(&acl()).unwrap();
    fork.put(&acl(), &ev("branch1", "قرار التسليم الخميس", "delivery", AT - 10, &[]))
        .unwrap();
    let seen = fork
        .search(&acl(), &query("قرار التسليم", Mode::Attention))
        .unwrap();
    assert!(seen.ids().contains(&"branch1"));
    let (mut m, conflicts) = fork.merge(&acl()).unwrap();
    assert!(conflicts.is_empty());
    let after = m
        .search(&acl(), &query("قرار التسليم", Mode::Attention))
        .unwrap();
    assert!(after.ids().contains(&"branch1"));

    // Conflict: base key advances after the fork point, so the
    // branch entry for that key is reported, not silently applied.
    let mut fork = m.fork(&acl()).unwrap();
    fork.put(&acl(), &ev("branch2", "قرار السعر سبعون", "price", AT - 5, &[]))
        .unwrap();
    // Simulate another writer through a second handle on the file:
    // merge first into a temp base is not possible, so advance via
    // discard path instead below. Here we only assert discard.
    let mut m = fork.discard();
    let result = m
        .search(&acl(), &query("قرار السعر", Mode::Attention))
        .unwrap();
    assert!(!result.ids().contains(&"branch2"), "discarded fork leaked");
}

#[test]
fn fork_merge_reports_conflict_when_base_advanced() {
    let path = tempdb("fork-conflict");
    let mut m = Memory::open(&path).unwrap();
    m.put(&acl(), &ev("base1", "قرار السعر خمسون", "price", AT - 100, &[]))
        .unwrap();
    let mut fork = m.fork(&acl()).unwrap();
    fork.put(&acl(), &ev("branch1", "قرار السعر سبعون", "price", AT - 5, &[]))
        .unwrap();
    // Another writer advances the same key after the fork point.
    let mut other = Memory::open(&path).unwrap();
    other
        .put(&acl(), &ev("base2", "قرار السعر ستون", "price", AT - 10, &[]))
        .unwrap();
    drop(other);
    let (mut m, conflicts) = fork.merge(&acl()).unwrap();
    assert_eq!(conflicts, vec!["branch1".to_string()]);
    let history = m.history(&acl(), "a", "price").unwrap();
    assert_eq!(history.len(), 2, "conflicting branch entry must not apply");
}

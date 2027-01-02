//! Attention ranking: declared evaluation set (before/after) plus
//! behavior guarantees. The evaluation compares the previous BM25
//! mode with `Mode::Attention` on the same stored memories, same
//! budget/seeds, and one labeled relevant memory per query.

use mt_anie_core::*;
use std::path::PathBuf;

const AT: i64 = 1_700_000_000;

fn tempdb(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mt-anie-attention-{tag}-{}-{:?}",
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
        SearchPolicy::new(mode, 100_000, 12, 0).unwrap(),
    )
    .unwrap()
}

fn ev(id: &str, body: &str, key: &str, effective: i64) -> Evidence {
    Evidence::new(id, "a", body, key, effective, vec![]).unwrap()
}

/// (id, body) — relevant memories plus distractors sharing terms.
fn corpus() -> Vec<Evidence> {
    let docs: &[(&str, &str)] = &[
        ("coffee", "اشترينا قهوة عربية من المورد بسعر جيد"),
        ("car", "السيارة الجديدة وصلت الى المعرض صباح اليوم"),
        ("car-delivery", "تسليم السيارة للعميل غدا بعد الفحص"),
        ("invoice-pay", "the invoice payment is due next week"),
        ("invoice-ar", "فاتورة المورد رقم خمسة جاهزة للمراجعة"),
        ("meeting-phrase", "اجتماع العميل يوم الاحد لمناقشة العقد"),
        ("sugar-price", "سعر السكر ارتفع في السوق هذا الاسبوع"),
        ("phone", "هاتف العميل مسجل في ملف المتابعة"),
        ("warehouse", "المخزن الرئيسي يستقبل البضاعة يوميا"),
        ("sugar-buy", "اشتري السكر من السوق بالجملة"),
        ("shipping", "توصيل الطلبات داخل المدينة سريع"),
        ("employee", "موظف جديد انضم الى فريق المبيعات"),
        ("customer", "عميل مهم طلب عرض سعر جديد"),
        ("meeting-ar", "اجتماع الفريق الاسبوعي في المكتب"),
        ("coffee-price", "سعر قهوة الاسبريسو ثابت هذا الشهر"),
        ("goods", "المخزن يستقبل بضاعة الموردين كل صباح"),
        ("pay-invoice", "دفع الفاتورة تم نقدا في الخزينة"),
        // Distractors: repeated common terms, no labeled relevance.
        ("d1", "العميل العميل العميل سال عن العميل"),
        ("d2", "السكر السكر السكر في المخزن"),
        ("d3", "فاتورة فاتورة فاتورة قديمة ملغاة"),
        ("d4", "الاجتماع الاجتماع الاجتماع مؤجل"),
        ("d5", "سعر سعر سعر كل شيء يتغير"),
        ("d6", "المورد المورد المورد تاخر كثيرا"),
        ("d7", "اليوم اليوم اليوم عمل طويل"),
        ("d8", "السيارة السيارة تحتاج صيانة دورية"),
        ("d9", "قهوة الصباح في المكتب مجانية"),
        ("d10", "invoice invoice invoice archived copy"),
        ("d11", "payment payment payment reminder sent"),
        ("d12", "delivery delivery delivery schedule posted"),
        ("d13", "meeting meeting meeting room booked"),
        ("d14", "customer customer customer list updated"),
        ("d15", "warehouse warehouse warehouse door repaired"),
        ("d16", "phone phone phone battery empty"),
        ("d17", "employee employee employee handbook printed"),
        ("d18", "car car car wash near office"),
        ("d19", "العميل طلب السكر والقهوة معا"),
        ("d20", "المخزن والعميل والمورد في اجتماع"),
    ];
    docs.iter()
        .enumerate()
        .map(|(i, (id, body))| ev(id, body, "", AT - 86_400 * (i as i64 + 1)))
        .collect()
}

/// (query, relevant id)
fn labeled() -> Vec<(&'static str, &'static str)> {
    vec![
        ("قهوه", "coffee"),
        ("بن", "coffee"),
        ("عربيه", "car"),
        ("car delivery", "car-delivery"),
        ("invoices payments", "invoice-pay"),
        ("فاتوره", "invoice-ar"),
        ("اجتماع العميل", "meeting-phrase"),
        ("سعر السكر", "sugar-price"),
        ("موبايل", "phone"),
        ("warehouse stock", "warehouse"),
        ("شراء السكر", "sugar-buy"),
        ("delivery shipping", "shipping"),
        ("employee salary", "employee"),
        ("customer complaint", "customer"),
        ("meeting notes", "meeting-ar"),
        ("ثمن القهوة", "coffee-price"),
        ("مستودع بضاعة", "goods"),
        ("سداد الفاتورة", "pay-invoice"),
    ]
}

fn metrics(mode: Mode) -> (f64, f64) {
    let mut m = Memory::open(&tempdb(&format!("eval-{mode:?}"))).unwrap();
    m.put_batch(&acl(), &corpus()).unwrap();
    let cases = labeled();
    let mut recall = 0.0;
    let mut rr = 0.0;
    for (text, relevant) in &cases {
        let result = m.search(&acl(), &query(text, mode)).unwrap();
        let ids = result.ids();
        if ids.iter().take(5).any(|id| id == relevant) {
            recall += 1.0;
        }
        if !ids.iter().take(5).any(|id| id == relevant) {
            println!("miss {mode:?} q={text:?} want={relevant} got={ids:?}");
        }
        if let Some(pos) = ids.iter().position(|id| id == relevant) {
            rr += 1.0 / (pos as f64 + 1.0);
        }
    }
    (recall / cases.len() as f64, rr / cases.len() as f64)
}

#[test]
fn attention_improves_recall_and_mrr_on_declared_set() {
    let (bm25_recall, bm25_mrr) = metrics(Mode::Bm25);
    let (att_recall, att_mrr) = metrics(Mode::Attention);
    println!(
        "declared set: {} queries, {} memories | BM25 recall@5={bm25_recall:.3} MRR={bm25_mrr:.3} | Attention recall@5={att_recall:.3} MRR={att_mrr:.3}",
        labeled().len(),
        corpus().len()
    );
    assert!(att_recall >= bm25_recall, "recall regressed");
    assert!(att_mrr > bm25_mrr, "MRR did not improve");
}

#[test]
fn attention_scores_are_explainable_and_weights_sum_to_one() {
    let mut m = Memory::open(&tempdb("scores")).unwrap();
    m.put_batch(&acl(), &corpus()).unwrap();
    let result = m
        .search(&acl(), &query("سعر السكر", Mode::Attention))
        .unwrap();
    assert!(!result.records().is_empty());
    assert_eq!(result.scores().len(), result.records().len());
    let sum: f64 = result.scores().iter().map(|s| s.weight()).sum();
    assert!((sum - 1.0).abs() < 1e-9, "weights sum {sum}");
    for (record, score) in result.records().iter().zip(result.scores()) {
        assert_eq!(record.seq(), score.seq());
        assert!(!score.matched_terms().is_empty());
    }
    // Non-attention modes keep the previous shape: no scores.
    let plain = m.search(&acl(), &query("سعر السكر", Mode::Bm25)).unwrap();
    assert!(plain.scores().is_empty());
}

#[test]
fn attention_never_blends_or_rewrites_bodies() {
    let mut m = Memory::open(&tempdb("provenance")).unwrap();
    let entries = vec![
        ev("old", "قرار السعر خمسون جنيها", "price", AT - 1000),
        ev("new", "قرار السعر ستون جنيها", "price", AT - 10),
        ev("other", "قرار التسليم يوم الخميس", "delivery", AT - 10),
    ];
    m.put_batch(&acl(), &entries).unwrap();
    let result = m
        .search(&acl(), &query("قرار السعر", Mode::Attention))
        .unwrap();
    // Bodies and provenance are byte-identical to what was stored.
    for record in result.records() {
        let stored = entries
            .iter()
            .find(|e| e.id() == record.evidence().id())
            .unwrap();
        assert_eq!(record.evidence().body(), stored.body());
        assert_eq!(record.evidence().key(), stored.key());
        assert_eq!(record.evidence().effective(), stored.effective());
    }
    // The current head of a contradicted key ranks first.
    assert_eq!(result.ids().first(), Some(&"new"));
}

#[test]
fn attention_is_deterministic_and_handles_empty_query() {
    let mut m = Memory::open(&tempdb("determinism")).unwrap();
    m.put_batch(&acl(), &corpus()).unwrap();
    let a = m.search(&acl(), &query("قهوه", Mode::Attention)).unwrap();
    let b = m.search(&acl(), &query("قهوه", Mode::Attention)).unwrap();
    assert_eq!(a.ids(), b.ids());
    let empty = m.search(&acl(), &query("   ", Mode::Attention)).unwrap();
    assert!(empty.records().is_empty());
    assert_eq!(empty.state(), "insufficient");
}

#[test]
fn attention_random_inputs_never_panic() {
    let mut m = Memory::open(&tempdb("fuzz")).unwrap();
    m.put_batch(&acl(), &corpus()).unwrap();
    // Deterministic xorshift fuzz over query text.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let alphabet: Vec<char> = "ابجدهوزحطيكلمنسعفصقرشت0123 abcXYZ_\"'()*-".chars().collect();
    for _ in 0..500 {
        let mut text = String::new();
        for _ in 0..40 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            text.push(alphabet[(state % alphabet.len() as u64) as usize]);
        }
        let result = m
            .search(&acl(), &query(&text, Mode::Attention))
            .unwrap();
        assert_eq!(result.scores().len(), result.records().len());
    }
}

#[test]
fn attention_concurrent_readers_agree() {
    let path = tempdb("concurrent");
    {
        let mut m = Memory::open(&path).unwrap();
        m.put_batch(&acl(), &corpus()).unwrap();
    }
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let path = path.clone();
            std::thread::spawn(move || {
                let mut m = Memory::open(&path).unwrap();
                let mut last = Vec::new();
                for _ in 0..50 {
                    let r = m
                        .search(&acl(), &query("سعر السكر", Mode::Attention))
                        .unwrap();
                    last = r.ids().iter().map(|s| s.to_string()).collect::<Vec<_>>();
                }
                last
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(results.windows(2).all(|w| w[0] == w[1]));
    assert_eq!(results[0].first().map(String::as_str), Some("sugar-price"));
}

#[test]
fn attention_pool_is_bounded_and_fast_enough() {
    let mut m = Memory::open(&tempdb("perf")).unwrap();
    let entries: Vec<Evidence> = (0..2000)
        .map(|i| {
            ev(
                &format!("doc{i}"),
                &format!("ذاكرة رقم {i} عن العميل والمخزن والفاتورة والسكر"),
                "",
                AT - i,
            )
        })
        .collect();
    for chunk in entries.chunks(500) {
        m.put_batch(&acl(), chunk).unwrap();
    }
    let start = std::time::Instant::now();
    for _ in 0..100 {
        let r = m
            .search(&acl(), &query("فاتورة العميل", Mode::Attention))
            .unwrap();
        assert_eq!(r.records().len(), 12);
    }
    let elapsed = start.elapsed();
    println!(
        "attention perf: 2000 memories, 100 queries, {:?} total ({:?}/query), release build",
        elapsed,
        elapsed / 100
    );
    assert!(elapsed.as_secs() < 10, "attention search too slow: {elapsed:?}");
}

/// Bridge / multi-hop evaluation baseline: each question needs two
/// linked memories together (the bridge entity is named in one and
/// described in the other). This only measures retrieval of both
/// ends within the top 5; it does not add a graph layer to this
/// release. Graph mode is measured as a reference because it
/// already follows declared links.
fn bridge_corpus() -> Vec<Evidence> {
    let docs: &[(&str, &str, &str, &[&str])] = &[
        ("b1a", "المورد الرئيسي للسكر هو شركة النور", "sugar-supplier", &["company-nour"]),
        ("b1b", "شركة النور عنوانها في مدينة نصر", "company-nour", &[]),
        ("b2a", "مدير فرع الاسكندرية هو الاستاذ كريم", "branch-manager", &["person-karim"]),
        ("b2b", "الاستاذ كريم رقم هاتفه مسجل عند السكرتارية", "person-karim", &[]),
        ("b3a", "the main coffee supplier is Nile Trading", "coffee-supplier", &["nile-trading"]),
        ("b3b", "Nile Trading warehouse is in October city", "nile-trading", &[]),
        ("b4a", "عميل مشروع الجاردينيا هو شركة الافق", "gardenia-client", &["ofoq"]),
        ("b4b", "شركة الافق موعد تسليمها يوم الخميس", "ofoq", &[]),
        ("b5a", "the delivery captain for zone seven is Omar", "zone-captain", &["omar"]),
        ("b5b", "Omar motorcycle plate ends with 742", "omar", &[]),
        ("b6a", "محاسب الشركة الجديد اسمه سامح", "accountant", &["sameh"]),
        ("b6b", "سامح يراجع الفواتير كل يوم اثنين", "sameh", &[]),
        ("bd1", "السكر والقهوة في المخزن الرئيسي", "", &[]),
        ("bd2", "عنوان المكتب في وسط البلد", "", &[]),
        ("bd3", "هاتف السكرتارية يعمل حتى الخامسة", "", &[]),
        ("bd4", "تسليم الطلبات يوم الخميس والجمعة", "", &[]),
    ];
    docs.iter()
        .enumerate()
        .map(|(i, (id, body, key, links))| {
            Evidence::new(
                id,
                "a",
                body,
                key,
                AT - 86_400 * (i as i64 + 1),
                links.iter().map(|s| s.to_string()).collect(),
            )
            .unwrap()
        })
        .collect()
}

#[test]
fn bridge_questions_both_ends_baseline() {
    // (question, first memory, bridge memory)
    let cases: &[(&str, &str, &str)] = &[
        ("عنوان مورد السكر", "b1a", "b1b"),
        ("هاتف مدير فرع الاسكندرية", "b2a", "b2b"),
        ("coffee supplier warehouse", "b3a", "b3b"),
        ("موعد تسليم عميل الجاردينيا", "b4a", "b4b"),
        ("delivery captain motorcycle plate", "b5a", "b5b"),
        ("محاسب الشركة يراجع الفواتير", "b6a", "b6b"),
    ];
    for mode in [Mode::Bm25, Mode::Attention, Mode::Graph] {
        let mut m = Memory::open(&tempdb(&format!("bridge-{mode:?}"))).unwrap();
        m.put_batch(&acl(), &bridge_corpus()).unwrap();
        let mut both = 0usize;
        for (text, first, second) in cases {
            let policy = SearchPolicy::new(mode, 100_000, 12, 2).unwrap();
            let q = Query::new(text, AT, i64::MAX, vec![], policy).unwrap();
            let result = m.search(&acl(), &q).unwrap();
            let top5: Vec<&str> = result.ids().into_iter().take(5).collect();
            if top5.contains(first) && top5.contains(second) {
                both += 1;
            } else {
                println!("bridge miss {mode:?} q={text:?} want=({first},{second}) got={top5:?}");
            }
        }
        println!(
            "bridge baseline {mode:?}: both-ends@5 = {both}/{} ({:.3})",
            cases.len(),
            both as f64 / cases.len() as f64
        );
        if mode == Mode::Attention {
            assert!(both >= 4, "attention bridge baseline regressed: {both}");
        }
    }
}

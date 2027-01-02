//! MT-ANIE V1 reproducible, synthetic bilingual retrieval evaluation.
#[path = "evaluation/data.rs"]
mod data;

use mt_anie_core::{Access, Memory, Mode, Query, SearchPolicy};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Default)]
struct Totals {
    n: usize,
    recall: f64,
    rr: f64,
    bridges: usize,
    complete: usize,
}

fn measure(gold: &[String], ids: &[&str]) -> (f64, f64) {
    let top = &ids[..ids.len().min(5)];
    let hits = gold.iter().filter(|id| top.contains(&id.as_str())).count();
    let first = ids.iter().position(|id| gold.iter().any(|g| g == id));
    (hits as f64 / gold.len() as f64, first.map_or(0.0, |r| 1.0 / (r + 1) as f64))
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (docs, cases) = data::corpus();
    if args.first().is_some_and(|arg| arg == "--labels") {
        for c in cases {
            println!("{}", c.label());
        }
        return;
    }
    let name = args.first().expect("use attention, linked or --labels");
    assert!(matches!(name.as_str(), "attention" | "linked"));
    let mode = Mode::parse(name).unwrap();
    let access = Access::new("eval", vec!["desk".into()], vec!["desk".into()]).unwrap();
    let mut db = Memory::open(Path::new(":memory:")).unwrap();
    db.put_batch(&access, &docs).unwrap();
    let mut totals = BTreeMap::<&str, Totals>::new();
    let policy = SearchPolicy::new(mode, 100_000, 12, 2).unwrap();
    let mut stale = 0;
    for case in cases {
        let query = Query::new(&case.text, case.at, case.known, vec![], policy).unwrap();
        let result = db.search(&access, &query).unwrap();
        let ids = result.ids();
        let (recall, rr) = measure(&case.gold, &ids);
        if args.iter().any(|arg| arg == "--rows") {
            println!("ROW\t{}\t{recall:.9}\t{rr:.9}\t{}", case.label(), ids.join(","));
        }
        if matches!(case.kind, "current" | "historical" | "known") {
            let opposite = if case.kind == "current" { "-old" } else { "-new" };
            let forbidden = format!("{}{opposite}", case.gold[0].split_once('-').unwrap().0);
            stale += usize::from(ids.contains(&forbidden.as_str()));
        }
        let bridge = case.gold.len() > 1;
        let mut groups = vec!["all", case.lang, case.kind];
        if bridge {
            groups.push(if case.declared { "declared_paths" } else { "inferred_paths" });
        }
        for group in groups {
            let t = totals.entry(group).or_default();
            t.n += 1;
            t.recall += recall;
            t.rr += rr;
            t.bridges += usize::from(bridge);
            t.complete += usize::from(bridge && recall == 1.0);
        }
    }
    println!("SUMMARY {name} memories={} wrong_version={stale}", docs.len());
    for (group, t) in totals {
        println!("SUMMARY {name} {group} n={} recall5={:.6} mrr={:.6} bridge5={}/{}",
            t.n, t.recall / t.n as f64, t.rr / t.n as f64, t.complete, t.bridges);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_path_endpoint_is_partial_recall_and_rank_six_is_outside_top_five() {
        let gold = ["a".to_owned(), "b".to_owned()];
        assert_eq!(measure(&gold, &["x", "a", "y", "z", "q", "b"]), (0.5, 0.5));
        assert_eq!(measure(&gold, &["a", "a"]), (0.5, 1.0));
        assert_eq!(measure(&gold, &["x", "y", "z", "r", "s", "a"]), (0.0, 1.0 / 6.0));
        assert_eq!(measure(&gold, &[]), (0.0, 0.0));
    }

    #[test]
    fn depot_closing_times_are_real_clock_hours() {
        let (docs, _) = data::corpus();
        let mut n = 0;
        for e in docs.iter().filter(|e| e.body().contains("closes at") || e.body().contains("يغلق الساعة")) {
            let hour: usize = e.body().split_whitespace().last().unwrap().parse().unwrap();
            assert!(hour < 24, "{}", e.body());
            n += 1;
        }
        assert_eq!(n, 24);
    }

    #[test]
    fn gold_ids_exist_and_are_visible_in_the_labeled_snapshot() {
        let (docs, cases) = data::corpus();
        assert_eq!(docs.len(), 576);
        for c in cases {
            for id in c.gold {
                let pos = docs.iter().position(|e| e.id() == id).unwrap();
                let doc = &docs[pos];
                assert!(doc.effective() <= c.at && (pos as i64) < c.known);
                if !doc.key().is_empty() {
                    assert!(!docs.iter().enumerate().skip(pos + 1).any(|(i, e)| {
                        (i as i64) < c.known && e.effective() <= c.at && e.key() == doc.key()
                    }));
                }
            }
        }
    }
}

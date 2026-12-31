//! Bench: put 10 batches x 2048, then 2000 searches. Same workload as parity/bench.py.
use mt_anie_core::*;
use std::time::Instant;

fn main() {
    let dir = std::env::temp_dir().join(format!("mt-anie-bench-rust-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut m = Memory::open(&dir.join("db")).unwrap();
    let acl = Access::new("alpha", vec!["a".into()], vec!["a".into()]).unwrap();
    let t = Instant::now();
    for batch in 0..10 {
        let entries: Vec<Evidence> = (0..2048)
            .map(|i| {
                Evidence::new(
                    &format!("e{}-{i}", batch),
                    "a",
                    &format!("orchard tree seed number {i} retention policy shipping"),
                    "",
                    1,
                    vec![],
                )
                .unwrap()
            })
            .collect();
        m.put_batch(&acl, &entries).unwrap();
    }
    let put_s = t.elapsed().as_secs_f64();
    let q = Query::new("orchard retention", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::default()).unwrap();
    let t = Instant::now();
    let mut total_ids = 0;
    for _ in 0..2000 {
        total_ids += m.search(&acl, &q).unwrap().ids().len();
    }
    let search_s = t.elapsed().as_secs_f64();
    println!("put_20480_s={put_s:.3} search_2000_s={search_s:.3} total_ids={total_ids}");
}

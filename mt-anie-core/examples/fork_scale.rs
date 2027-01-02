//! Measure materializing a single large branch separately from parent queries.
#[path = "../src/bin/scale/workload.rs"]
mod workload;
use mt_anie_core::{Evidence, MergeOutcome, Mode, Query, SearchPolicy};
use std::time::Instant;

fn main() {
    workload::run(workload::FULL, |db, a| {
        let edit = Evidence::new("edit", "one", "orchard desk42", "draft", 5, vec![]).unwrap();
        let q = Query::new("orchard", 60, i64::MAX, vec![],
            SearchPolicy::new(Mode::Linked, 320, 1, 2).unwrap()).unwrap();
        let start = Instant::now();
        let mut f = db.fork(a, "one", "probe").unwrap();
        db.put_fork(a, &mut f, &edit).unwrap();
        let stage = start.elapsed();
        let start = Instant::now();
        let result = db.search_fork(a, &f, &q).unwrap();
        let search = start.elapsed();
        assert_eq!(result.ids(), ["edit", "r169", "r171"]);
        let start = Instant::now();
        let outcome = db.merge_fork(a, &f).unwrap();
        let merge = start.elapsed();
        assert_eq!(outcome, MergeOutcome::Merged(vec![100001]));
        println!("FORK stage_us={} search_us={} merge_us={} {}",
            stage.as_micros(), search.as_micros(), merge.as_micros(), workload::memory());
    });
}

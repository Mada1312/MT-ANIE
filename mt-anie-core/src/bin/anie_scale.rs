//! Rebuild from scratch for every run. Wall-clock measurements, no thresholds.
#[path = "scale/workload.rs"]
mod workload;

use mt_anie_core::{Mode, Query, SearchPolicy};
use std::time::Instant;

fn percentile(sorted: &[u128], percent: usize) -> u128 {
    sorted[(sorted.len() * percent).div_ceil(100) - 1]
}

fn print_times(name: &str, mut times: Vec<u128>) {
    times.sort_unstable();
    let us = |p| percentile(&times, p) as f64 / 1000.0;
    println!("SEARCH {name} n={} p50_us={:.3} p95_us={:.3} p99_us={:.3}",
        times.len(), us(50), us(95), us(99));
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let name = args.first().expect("use attention or linked");
    assert!(matches!(name.as_str(), "attention" | "linked"));
    let policy = SearchPolicy::new(Mode::parse(name).unwrap(), 320, 12, 2).unwrap();
    let (n, warm, samples) = if args.get(1).is_some_and(|s| s == "--smoke") {
        (workload::BATCH, 1, 8)
    } else {
        (workload::FULL, 12, 120)
    };
    println!("MODE {name} warm_per_class={warm}");
    workload::run(n, |db, a| {
        let mut selective = Vec::new();
        let mut broad = Vec::new();
        let mut returned = 0;
        let mut verified_paths = 0usize;
        for i in 0..warm + samples {
            let group = (i * 7919 + 37) % (n / 4);
            let ticket = format!("ticket{group}");
            let common = if i % 2 == 0 { "shipment" } else { "شحنة" };
            for (text, times) in [(ticket.as_str(), &mut selective), (common, &mut broad)] {
                let q = Query::new(text, 60, i64::MAX, vec![], policy).unwrap();
                let start = Instant::now();
                let result = db.search(a, &q).unwrap();
                let elapsed = start.elapsed().as_nanos();
                assert!(!result.records().is_empty());
                if text == ticket {
                    let ids = result.ids();
                    let base = group * 4;
                    assert_eq!(ids[0], format!("r{}", base + 2));
                    if name == "linked" {
                        assert_eq!(ids[1], format!("r{}", base + 1));
                        assert_eq!(ids[2], format!("r{}", base + 3));
                        verified_paths += usize::from(i >= warm);
                    }
                }
                if i >= warm {
                    times.push(elapsed);
                    returned += result.records().len();
                }
            }
        }
        print_times("selective", selective);
        print_times("broad", broad);
        println!("RETURNED records={returned} verified_paths={verified_paths}");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_uses_ceiling_and_one_based_position() {
        let data: Vec<_> = (1..=120).collect();
        assert_eq!(percentile(&data, 50), 60);
        assert_eq!(percentile(&data, 95), 114);
        assert_eq!(percentile(&data, 99), 119);
        assert_eq!(percentile(&[4], 99), 4);
    }

    #[test]
    fn full_workload_ends_with_a_correction_and_two_inferable_hops() {
        assert_eq!(workload::FULL, 100_000);
        assert_eq!(workload::FULL / workload::BATCH, 100);
        let r = workload::row;
        assert_eq!(r(99999).key(), r(99996).key());
        assert!(r(99999).effective() > r(99996).effective());
        assert!(r(99998).body().contains(r(99997).key()));
        assert!(r(99997).body().contains(r(99996).key()));
        assert!(r(99998).links().is_empty());
    }
}

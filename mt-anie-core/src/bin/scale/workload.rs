//! Shared, deterministic corpus. Every four writes include two inferred
//! edges and a correction. One tenant, one conversation, one connection.
use mt_anie_core::{sqlite_version, Access, Evidence, Memory};
use std::fs;
use std::time::Instant;

pub const FULL: usize = 100_000;
pub const BATCH: usize = 1000;

pub fn row(i: usize) -> Evidence {
    let group = i / 4;
    let site = format!("site{group}");
    let desk = format!("desk{group}");
    let (body, key) = match (i % 4, group % 2) {
        (0, 0) => ("counter closed".into(), site),
        (0, _) => ("الشباك مغلق".into(), site),
        (1, 0) => (format!("dispatch via {site}"), desk),
        (1, _) => (format!("توزيع عبر {site}"), desk),
        (2, 0) => (format!("shipment ticket{group} handled by {desk}"), String::new()),
        (2, _) => (format!("شحنة ticket{group} لدى {desk}"), String::new()),
        (_, 0) => ("counter open".into(), site),
        _ => ("الشباك مفتوح".into(), site),
    };
    Evidence::new(&format!("r{i}"), "one", &body, &key, 1 + (i % 4) as i64, vec![]).unwrap()
}

pub fn memory() -> String {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let read = |label: &str| status.lines()
        .find(|line| line.starts_with(label))
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("unavailable");
    format!("rss_kib={} hwm_kib={}", read("VmRSS:"), read("VmHWM:"))
}

pub fn run(count: usize, sample: impl FnOnce(&mut Memory, &Access)) {
    let dir = std::env::temp_dir().join(format!("mt-anie-scale-{}", std::process::id()));
    // Fail on collisions. Never clean up a directory that we did not create.
    fs::create_dir(&dir).unwrap();
    let path = dir.join("memories.db");
    let mut db = Memory::open(&path).unwrap();
    let a = Access::new("scale", vec!["one".into()], vec!["one".into()]).unwrap();
    let start = Instant::now();
    for base in (0..count).step_by(BATCH) {
        let batch: Vec<_> = (base..base + BATCH).map(row).collect();
        let ids = db.put_batch(&a, &batch).unwrap();
        assert_eq!(ids.last().copied(), Some((base + BATCH) as i64));
    }
    let seconds = start.elapsed().as_secs_f64();
    println!("LOAD memories={count} batches={} sqlite={} seconds={seconds:.6} db_bytes={} {}",
        count / BATCH, sqlite_version(), fs::metadata(&path).unwrap().len(), memory());
    sample(&mut db, &a);
    println!("END {}", memory());
    drop(db);
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}

//! Cross-implementation DB check: `crossdb write <path>` / `crossdb read <path>`.
use mt_anie_core::*;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut m = Memory::open(Path::new(&args[2])).unwrap();
    let acl = Access::new("alpha", vec!["a".into()], vec!["a".into()]).unwrap();
    match args[1].as_str() {
        "write" => {
            let seq = m
                .put(
                    &acl,
                    &Evidence::new("r1", "a", "rust written سرية", "", 5, vec![])
                        .unwrap(),
                )
                .unwrap();
            println!("wrote seq={seq}");
        }
        _ => {
            let q = Query::new("سرية", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::default())
                .unwrap();
            let r = m.search(&acl, &q).unwrap();
            println!("ids={} state={} units={}", r.ids().join(","), r.state(), r.units());
            for rec in r.records() {
                println!(
                    "record seq={} id={} body={} key={} eff={} links={:?}",
                    rec.seq(), rec.evidence().id(), rec.evidence().body(), rec.evidence().key(),
                    rec.evidence().effective(), rec.evidence().links()
                );
            }
        }
    }
}

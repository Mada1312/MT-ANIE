//! Smoke-test the real release workload with reduced counts in ordinary CI.
use std::process::Command;

#[test]
fn scale_harness_reports_separate_samples_and_memory() {
    let exe = option_env!("CARGO_BIN_EXE_anie_scale").expect("missing scale harness");
    let out = Command::new(exe).args(["linked", "--smoke"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report = String::from_utf8(out.stdout).unwrap();
    for marker in [
        "memories=1000 ", "batches=1 ", "selective n=8 ", "broad n=8 ",
        "p50_us=", "p95_us=", "p99_us=", "rss_kib=", "hwm_kib=", "db_bytes=",
    ] {
        assert!(report.contains(marker), "missing {marker} in {report}");
    }
}

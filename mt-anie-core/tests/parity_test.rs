//! Golden parity is part of `cargo test`: the parity bin output must equal
//! parity/expected.txt (generated from the qualified Python core by
//! parity/scenarios.py) byte for byte.
use std::process::Command;

#[test]
fn golden_parity_matches_python_expected() {
    let expected = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../parity/expected.txt"
    ))
    .expect("parity/expected.txt");
    let out = Command::new(env!("CARGO_BIN_EXE_parity"))
        .output()
        .expect("run parity bin");
    assert!(out.status.success(), "parity bin failed: {out:?}");
    let actual = String::from_utf8(out.stdout).expect("utf8");
    assert_eq!(
        actual.trim_end(),
        expected.trim_end(),
        "golden parity diverged from Python expected.txt"
    );
    assert_eq!(actual.lines().count(), 71);
}

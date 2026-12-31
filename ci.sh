#!/bin/sh
# Full verification gate: tests (incl. golden parity), clippy zero,
# Python-regenerated parity diff, differential fuzz with vocalised Arabic.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"
cargo test --release
cargo clippy --all-targets -- -D warnings
python3 mt-anie-core/tools/gen_unicode_tables.py | diff -u mt-anie-core/src/unicode_tables.rs -
python3 parity/scenarios.py > parity/expected.txt
cargo run --release -q -p mt-anie-core --bin parity > parity/rust.txt
diff parity/expected.txt parity/rust.txt
cargo build --release -q -p mt-anie-core --bin fuzzdrive
python3 parity/fuzz_differential.py "${FUZZ_TRIALS:-200}"
echo "CI OK"

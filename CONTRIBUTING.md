# Contributing

Thanks for looking at MT-ANIE. It is under testing and development, and
small on purpose.

## Ground rules

- Zero external crates. The core links the system SQLite directly; the
  adapter's JSON is hand-rolled. A dependency needs a strong reason and
  a discussion first.
- Fail closed. Corrupt data, invalid input, and misbehaving child
  processes must produce errors or cancellation, never silent repair,
  leaked frames, or unbounded buffering.
- Deadlines and cancellation are honored in every state: queued,
  writing, reloading, generating. A change that weakens this needs a
  regression test proving the new behavior.
- One responsibility per file. Match the existing module layout.

## Before sending a change

```sh
./ci.sh
FUZZ_TRIALS=1000 ./ci.sh   # if you touched tokenization, search, or JSON
```

`ci.sh` runs the full test suite, clippy with `-D warnings`, the golden
parity diff against the Python reference, and differential fuzzing.
All of it must pass.

## Tests

New behavior needs a test that fails without the change. For
deadline/cancel/isolation fixes, prefer a misbehaving child-process
shim (see `adapter/tests/regression_tests.rs`) over a mock that cannot
misbehave.

## Reporting bugs

Include: what you sent, what you expected, what happened, OS, Rust
version, and `sqlite3 --version` if the core is involved. For security
issues, see `SECURITY.md` instead of opening a public issue.

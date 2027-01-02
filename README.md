# MT-ANIE V1 — deterministic memory core + model adapter (Rust)

MT-ANIE is a small, deterministic memory layer for AI agents, plus a sidecar
adapter that puts a model process behind a strict contract. It is written
in Rust with **zero external crates**: the core talks to the system SQLite
library directly over FFI, and the adapter's JSON is hand-rolled and
strictly validated.

> **Status: under testing and development.**

Arabic version: [README_AR.md](README_AR.md).

If you are building an AI system, start with
[FOR_AI_SYSTEMS.md](FOR_AI_SYSTEMS.md): it explains what MT-ANIE does, how an
AI system uses it, and how the memory core and the model adapter fit
together.

## What MT-ANIE gives an AI system

- **Memory it can trust.** Every answer from memory is a pure function of
  stored evidence, access grants, and an explicit query policy — the same
  question over the same evidence always returns the same result.
- **The current fact, not a stale one.** Evidence is superseded by key and
  queried as of a point in time, so an updated fact replaces the old one
  instead of competing with it.
- **Isolation by construction.** Tenant and chat access grants are
  enforced on every read and write, so one conversation's memory stays
  inside that conversation.
- **A controlled model boundary.** Generation runs through the adapter,
  where deadlines and cancellation are honored in every state, responses
  are matched to their request, and the model process is bounded and
  supervised as a group.

## Components

### `mt-anie-core` — memory core

- Evidence store on SQLite (FTS5 + BM25), tenant/chat access grants
  enforced on every read and write.
- Temporal queries (`at`, `known` snapshot), supersession by key,
  graph expansion over evidence links with hop limits, required-term
  checks, and explicit search policies (bm25 / recent / temporal / graph / attention / spreading).
- `forget` with secure-delete (connection pragma + FTS config).
- Opt-in attention-inspired ranking (`Mode::Attention`): the query is
  Q, each memory's key/id/chat/links are its K, and the stored body is
  its V. A deterministic, explainable score (Arabic/English
  normalization, a small declared synonym table, trigram similarity,
  phrase, recency, supersession penalty) ranks whole records and
  returns per-record score components plus a softmax weight. Bodies
  are never blended or rewritten, and existing modes keep their exact
  previous behavior. On the declared evaluation set in
  `mt-anie-core/tests/attention_tests.rs` (18 labeled queries, 37
  memories), recall@5 moved 0.278 -> 1.000 and MRR 0.241 -> 0.880
  versus BM25; on 6 bridge questions needing two linked memories,
  both-ends@5 was 6/6 versus 4/6 for BM25. These are small declared
  sets, not a general quality claim.
- Spreading activation (`Mode::Spreading`): attention ranking plus
  deterministic activation along declared evidence links, decaying by
  half per hop within the policy hop limit. Linked memories surface
  even with no lexical match, and each score explains its activation
  component. On a declared hard bridge set (6 questions whose bridge
  memory shares no query term), both-ends@5 moved 0/6 -> 6/6 versus
  attention ranking alone.
- Bitemporal reads: `Query::as_of(valid_at, recorded_seq)` names the
  two time axes explicitly, and `Memory::history` returns every
  recorded version of a key; supersession never deletes history.
- Reciprocal Rank Fusion (`rrf_fuse`, `Memory::search_fused`) to
  combine MT-ANIE ranking with an external ranking such as RAG
  results, deterministically and with per-hit source tracking.
- Process-local fork (`Memory::fork`): try a branch of new evidence
  in an overlay, search base + overlay, then merge or discard.
  Merge reports entries whose key advanced in the base after the
  fork point instead of silently overwriting them.
- Byte-identical behavior to the reference Python core on a 71-line
  golden parity suite, including CPython 3.12 Unicode word/space
  classification (vocalised Arabic included), checked by differential
  fuzzing.

### `mt-anie-model-adapter` — sidecar contract (`mt-anie.v1`)

- 13 JSON-lines RPCs over stdio: register/load/unload model, generate,
  generate_stream, cancel, status, tokenize/detokenize (byte tokenizer,
  vocab 259), health, capabilities.
- The adapter checks the artifact SHA-256 at registration and on each
  load. It sends the path to the child and checks any path echoed in
  the acknowledgement.
- Deadline and cancellation honored while queued, while writing to the
  child, while waiting for a reload ack, and during generation. The
  server reserves each ID before starting the worker and processes a
  buffered follow-up cancel first.
- Frame isolation: responses are matched by request_id, load/unload acks
  by a monotonic op_id — a stale ack can never satisfy a later operation.
- The server admits up to 64 workers and 32 MiB of in-flight input.
  Child queues are bounded, with up to 256 KiB per output line.
  The adapter validates sampling parameters and uses each request ID once.
- The model runs as a child process (JSON-lines) in its own process
  group; recycle kills the whole group, grandchildren included.

## Quick start

Requirements: Rust stable, system `libsqlite3` development files.
Python 3.12 is needed only for the parity/fuzz reference checks.

```sh
cargo test --release
./ci.sh                 # tests + clippy -D warnings + parity + fuzz
FUZZ_TRIALS=1000 ./ci.sh
```

Run the adapter server with the built-in mock backend:

```sh
cargo run --release -p mt-anie-model-adapter --bin mt-anie-adapter -- \
  --backend mock --mock-tokens 72,105 --mock-delay-ms 10
```

Then speak JSON-lines on stdin, one request per line:

```json
{"id":"1","method":"health","params":{}}
{"id":"2","method":"capabilities","params":{}}
```

Responses echo the request `id` and may arrive out of order. The reader
handles cancellation, status and health while workers process other calls.

Use it as a library:

```rust
use mt_anie_core::{Access, Evidence, Memory, Query, SearchPolicy};

let mut memory = Memory::open(std::path::Path::new("memory.db"))?;
let writer = Access::new("tenant", vec!["chat-a".into()], vec!["chat-a".into()])?;
let evidence = Evidence::new("e1", "chat-a", "retention is 30 days", "retention", 1, vec![])?;
memory.put(&writer, &evidence)?;
let reader = Access::new("tenant", vec!["chat-a".into()], vec![])?;
let query = Query::new("retention", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::default())?;
let result = memory.search(&reader, &query)?;
println!("{:?}", result.ids());
```

## Repository layout

```
mt-anie-core/        memory core (SQLite FFI, no external crates)
adapter/          mt-anie.v1 sidecar adapter + mt-anie-adapter server binary
parity/           golden parity scenarios + differential fuzz vs the Python core
reference-python/ reference Python core used by the parity checks
FOR_AI_SYSTEMS.md how an AI system uses MT-ANIE
README_AR.md     Arabic version of this README
ci.sh             full verification gate
```

## License

Dual-licensed under MIT OR Apache-2.0, at your option.
See `LICENSE-MIT` and `LICENSE-APACHE`.

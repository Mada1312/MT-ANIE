# MT-ANIE V1 for AI systems

MT-ANIE is a deterministic memory layer for AI agents, with a sidecar
adapter that puts a model process behind a strict contract. This page
explains what MT-ANIE does and how an AI system uses it.

> **Status: under testing and development.**

## The idea in one paragraph

An AI system needs two things it can rely on: memory that returns the
same answer for the same evidence, and a model boundary that behaves
predictably under deadlines and cancellation. MT-ANIE provides both. The
memory core stores evidence and answers queries as a pure function of
that evidence, the caller's access grants, and an explicit query
policy. The adapter runs the model as a supervised child process and
speaks a small JSON-lines contract (`mt-anie.v1`), so generation is
requested, streamed, cancelled, and accounted for through one clear
interface.

## How an AI system uses the memory core

1. **Store evidence, not impressions.** When the system learns a fact,
   it writes an evidence record with a stable key, the conversation it
   belongs to, and the time it became known.
2. **Supersede by key.** When a fact changes, the new record supersedes
   the old one under the same key. Queries return the current fact;
   temporal queries can still ask what was known at an earlier time.
3. **Query before answering.** Before the model answers a question that
   depends on memory, the system searches MT-ANIE with the caller's tenant
   and chat grants and a chosen search policy (bm25, recent, temporal,
   graph expansion over evidence links, or attention-inspired ranking).
   The returned evidence ids
   are deterministic: same evidence, same grants, same policy, same
   result.
4. **Ground the answer.** The system passes the retrieved evidence to
   the model as context, so the answer is built on stored facts the
   system can point to, audit, and reproduce.
5. **Forget on request.** `forget` removes evidence with secure-delete,
   so a deletion request actually removes the content from the store
   and its full-text index.

With the attention policy, an AI system also receives an explainable
score per record: which terms matched, how much came from the memory's
key, phrase, recency, or a supersession penalty, and a normalized
weight across the returned records. Ranking never blends or rewrites
evidence; the system still receives whole stored records with their
provenance, so it can cite exactly what it used. This helps when a
question uses a synonym, a spelling variant (for example Arabic
ة/ه or hamza forms), or another language than the stored memory.

When a question needs two linked memories — for example the supplier
of an item and that supplier's address — the spreading policy follows
declared evidence links with decaying activation, so the bridge memory
surfaces even when it shares no word with the question. An AI system
can also ask bitemporal questions (`Query::as_of`: what was effective
then, as recorded by then), read the full history of a key, fuse
MT-ANIE ranking with its own retriever ranking via Reciprocal Rank
Fusion, and try a fork of new facts before merging it into memory.

Access grants are enforced on every read and write: a tenant or chat
only ever sees its own evidence. Arabic text is handled as first-class
input, including vocalised forms, in tokenization and search.

## How an AI system uses the model adapter

The adapter is a local sidecar. The AI system starts `mt-anie-adapter`,
registers a model artifact by path and SHA-256, loads it, and then
sends generation requests as JSON lines on stdin:

```json
{"id":"1","method":"health","params":{}}
{"id":"2","method":"capabilities","params":{}}
```

What the contract gives the calling system:

- **Identity pinning.** The artifact hash is verified at registration
  and re-verified at load, so the system knows exactly which model it
  is talking to.
- **Deadlines and cancellation that hold.** Every generation carries a
  deadline; a `cancel` is accepted immediately after `generate`, while
  the request is queued, and during generation.
- **Frame isolation.** Responses are matched by `request_id`, and
  load/unload acknowledgements by a monotonic `op_id`, so one request's
  output never appears in another request's stream.
- **Bounded resources.** Queues and line sizes are capped, sampling
  parameters are validated, and request ids are single-use.
- **Supervised model process.** The model runs in its own process
  group; recycling the backend stops the whole group and starts clean.

The full method set covers register/load/unload, generate,
generate_stream, cancel, status, tokenize/detokenize, health, and
capabilities.

## Putting it together

A typical request flow in an AI system built on MT-ANIE:

1. The user asks a question in a chat.
2. The system queries the memory core with that chat's grants and
   retrieves the relevant, current evidence.
3. The system builds a prompt from the question plus the retrieved
   evidence and sends it through the adapter with a deadline.
4. Tokens stream back matched to the request id; the system can cancel
   at any moment and the generation stops.
5. Anything new worth remembering is written back as evidence, under a
   key, in that chat's scope.

The result is an AI system whose memory is auditable and reproducible,
whose conversations stay isolated from each other, and whose model
calls are controlled by an explicit contract instead of hope.

## Getting started

Requirements: Rust stable and the system `libsqlite3` development
files.

```sh
cargo test --release
./ci.sh
cargo run --release -p mt-anie-model-adapter --bin mt-anie-adapter -- \
  --backend mock --mock-tokens 72,105 --mock-delay-ms 10
```

MT-ANIE is written in Rust with zero external crates and is dual-licensed
under MIT OR Apache-2.0. See [README.md](README.md) for the component
overview and a library usage example.

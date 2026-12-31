//! mt-anie.v1 sidecar model adapter, in Rust.
//!
//! What this is: the full mt-anie.v1 contract surface (all 13 RPCs)
//! implemented as a sidecar process boundary: capabilities, hardware
//! profile, resource status, model registration with artifact pin
//! verification, load/unload, generate + streaming events, cancel,
//! request status, exact byte tokenization (vocab 259), and health. The
//! `mt-anie-adapter` binary serves the same surface as JSON-lines over
//! stdin/stdout.
//!
//! Concurrency: every `Adapter` method takes `&self` (interior Mutex
//! state), so a generate in flight can be cancelled from another thread
//! or from inside its `on_event` callback via `Adapter::cancel_handle`.
//! Request ids are single-use for the adapter's lifetime; only in-flight
//! requests can be cancelled (unknown/terminal ids return false).
//!
//! What this is NOT: a proven link to any specific inference engine.
//! Generation is delegated to a Backend. ProcessBackend speaks a
//! documented JSON-lines protocol to a child process (see `backend`
//! module docs); wiring that child to a real model binary is the
//! integrator's step, and no such link is claimed or tested yet.

pub mod backend;
pub mod contract;
pub mod json;
pub mod sha256;

pub use backend::{Backend, MockBackend, ProcessBackend};
pub use contract::{
    Adapter, CancelHandle, Capabilities, GenerateEvent, GenerateRequest, GenerateResponse,
    HardwareProfile, Health, ModelIdentity, Refusal, RegisterOutcome, RequestState,
    ResourceStatus, SamplingParams, BOS, BYTE_VOCAB, EOS, PAD,
};

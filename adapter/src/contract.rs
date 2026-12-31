//! mt-anie.v1 contract implementation (engine.proto), sidecar side.
//! Typed refusals carry stable names, as the proto requires.
//!
//! Concurrency model: `Adapter` interior state sits behind a Mutex and
//! every method takes `&self`, so an `Adapter` shared in an `Arc` can run
//! a generate on one thread while another thread (or the `on_event`
//! callback itself, via `CancelHandle`) cancels it. No state lock is
//! held across a backend call or a user callback.
//!
//! Request-id lifecycle (idempotency identity, per proto): a request_id
//! is single-use for the lifetime of the adapter. The first submission
//! consumes the id whatever its outcome (completed, cancelled, or failed
//! validation); any resubmission — in-flight or after a terminal state —
//! is refused with `duplicate_request_id` and does not rerun. Only an
//! in-flight (submitted, not yet terminal) request can be cancelled:
//! `cancel_request` on an unknown or terminal id returns false and
//! creates no state (there is no pre-cancellation of future ids).

use crate::backend::{lock, Backend};
use crate::sha256;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::Mutex;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub name: String,
    pub detail: String,
}

impl Refusal {
    pub fn new(name: &str, detail: String) -> Self {
        Self {
            name: name.to_string(),
            detail,
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.name, self.detail)
    }
}

impl std::error::Error for Refusal {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelIdentity {
    pub architecture: String,
    pub model_version: String,
    pub weight_fingerprint: [u8; 32], // artifact SHA-256 pin
    pub tokenizer_identity: String,
    pub precision: String,
    pub max_context_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterOutcome {
    pub model_id: String,
    pub admitted: bool,
    pub refusal_reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub seed: u64,
    pub greedy: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 0.0,
            seed: 0,
            greedy: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    pub request_id: String,
    pub model_id: String,
    pub prompt_token_ids: Vec<u32>,
    pub max_new_tokens: u32,
    pub sampling: SamplingParams,
    pub stop_token_ids: Vec<u32>,
    pub deadline_unix_ms: i64,
    pub security_scope: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateResponse {
    pub request_id: String,
    pub token_ids: Vec<u32>,
    pub finish_reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateEvent {
    pub request_id: String,
    pub token_id: u32,
    pub finished: bool,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    Submitted,
    Admitted,
    Queued,
    Prefill,
    Decode,
    Completed,
    Cancelled,
    Failed,
    OutcomeUnknown,
}

impl RequestState {
    pub fn as_str(&self) -> &'static str {
        match self {
            RequestState::Submitted => "submitted",
            RequestState::Admitted => "admitted",
            RequestState::Queued => "queued",
            RequestState::Prefill => "prefill",
            RequestState::Decode => "decode",
            RequestState::Completed => "completed",
            RequestState::Cancelled => "cancelled",
            RequestState::Failed => "failed",
            RequestState::OutcomeUnknown => "outcome_unknown",
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            RequestState::Completed | RequestState::Cancelled | RequestState::Failed
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    pub engine_version: String,
    pub contract_version: String,
    pub model_architectures: Vec<String>,
    pub quantization_formats: Vec<String>,
    pub cpu_only_supported: bool,
    pub gpu_optional: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Health {
    pub healthy: bool,
}

/// HardwareProfile (engine.proto). RAM figures come from /proc/meminfo
/// on Linux and are 0 = unknown elsewhere; `memory_limit_bytes` is the
/// cgroup v2 limit (/sys/fs/cgroup/memory.max) or 0 = unknown/unlimited.
/// `cpu_tier` is a coarse heuristic from core count + vector features,
/// not a benchmark. `cpu_features` is the subset of /proc/cpuinfo flags
/// this adapter knows to look for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub architecture: String,
    pub logical_cores: u32,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub memory_limit_bytes: u64,
    pub cpu_tier: String,
    pub cpu_features: Vec<String>,
}

/// ResourceStatus (engine.proto), honest approximations:
/// - `capacity_bytes`: cgroup memory limit if set, else total RAM
///   (0 = unknown on non-Linux without a cgroup limit).
/// - `available_bytes`: MemAvailable, capped at capacity when known.
/// - `reserved_bytes` / `committed_bytes`: artifact size of the resident
///   model (the memory this adapter has committed to keep resident);
///   the backend's true working set is not measurable from here.
/// - `reclaimable_bytes`: 0 (nothing this adapter can hand back on ask).
/// - `headroom_bytes`: available − reserved, saturating at 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceStatus {
    pub capacity_bytes: u64,
    pub headroom_bytes: u64,
    pub reserved_bytes: u64,
    pub committed_bytes: u64,
    pub reclaimable_bytes: u64,
    pub available_bytes: u64,
}

/// Byte tokenizer: vocab 259, BOS=256, EOS=257, PAD=258.
/// Tokenize inserts no BOS/EOS (proto contract).
pub const BYTE_VOCAB: u32 = 259;
pub const BOS: u32 = 256;
pub const EOS: u32 = 257;
pub const PAD: u32 = 258;

pub const MAX_MODEL_ID_LEN: usize = 128;
pub const MAX_REQUEST_ID_LEN: usize = 128;
pub const MAX_SECURITY_SCOPE_LEN: usize = 256;
pub const MAX_CONTEXT_TOKENS_CAP: u32 = 16_777_216;
pub const MAX_TEMPERATURE: f32 = 10.0;

pub const SUPPORTED_ARCHITECTURES: &[&str] = &["mt-anie-byte"];
pub const SUPPORTED_QUANTIZATION_FORMATS: &[&str] = &["gguf"];
pub const TOKENIZER_IDENTITY: &str = "byte-259";

/// Cloneable, Send handle for cancelling an in-flight request from
/// another thread or from inside the `on_event` callback. Obtained from
/// `Adapter::cancel_handle`. `cancel` returns true only for a known
/// in-flight request; unknown/terminal ids return false.
#[derive(Clone)]
pub struct CancelHandle {
    cancel: Arc<dyn Fn(&str) -> bool + Send + Sync>,
}

impl CancelHandle {
    pub fn cancel(&self, request_id: &str) -> bool {
        (self.cancel)(request_id)
    }
}

impl std::fmt::Debug for CancelHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CancelHandle")
    }
}

struct Registered {
    identity: ModelIdentity,
    artifact_path: PathBuf,
    artifact_size: u64,
    fingerprint: [u8; 32],
    resident: bool,
    generation: u64,
}

#[derive(Default)]
struct State {
    models: HashMap<String, Registered>,
    resident: Option<String>,
    states: HashMap<String, RequestState>,
    cancel_flags: HashMap<String, Arc<AtomicBool>>,
    /// Ids consumed by `reserve_request` whose generate has not yet
    /// started (server registers synchronously before spawning the
    /// generate thread, so an immediate cancel can never race ahead
    /// of registration and be refused).
    reserved: HashSet<String>,
    next_generation: u64,
}

struct Inner<B: Backend> {
    backend: B,
    state: Mutex<State>,
    /// Serializes load/unload transitions against each other. Generate
    /// and cancel never take it.
    load_lock: Mutex<()>,
    /// Serializes generations against each other (one resident model).
    /// A queued generate polls its deadline/cancel flag while waiting
    /// and returns cancelled promptly without ever reaching the
    /// backend; it does not wait for the running generation to finish.
    generate_gate: Mutex<()>,
}

pub struct Adapter<B: Backend> {
    inner: Arc<Inner<B>>,
}

fn cancel_in<B: Backend>(inner: &Inner<B>, request_id: &str) -> bool {
    let flag = {
        let state = lock(&inner.state);
        match state.states.get(request_id) {
            Some(s) if !s.is_terminal() => match state.cancel_flags.get(request_id) {
                Some(flag) => flag.clone(),
                None => return false,
            },
            // Unknown or terminal: not cancellable, no state created.
            _ => return false,
        }
    };
    flag.store(true, Ordering::SeqCst);
    inner.backend.cancel(request_id);
    true
}

fn now_unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn valid_model_id(model_id: &str) -> bool {
    if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_LEN {
        return false;
    }
    if model_id.contains("..") || model_id.ends_with('.') {
        return false;
    }
    let mut chars = model_id.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() || c.is_ascii_digit() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "._-".contains(c))
}

fn validate_identity(identity: &ModelIdentity) -> Option<&'static str> {
    if !SUPPORTED_ARCHITECTURES.contains(&identity.architecture.as_str()) {
        return Some("invalid_architecture");
    }
    if identity.model_version.is_empty()
        || identity.model_version.len() > 128
        || identity.model_version.chars().any(|c| c.is_control())
    {
        return Some("invalid_model_version");
    }
    if identity.weight_fingerprint == [0u8; 32] {
        return Some("invalid_weight_fingerprint");
    }
    if identity.tokenizer_identity != TOKENIZER_IDENTITY {
        return Some("invalid_tokenizer_identity");
    }
    if !SUPPORTED_QUANTIZATION_FORMATS.contains(&identity.precision.as_str()) {
        return Some("invalid_precision");
    }
    if identity.max_context_tokens == 0
        || identity.max_context_tokens > MAX_CONTEXT_TOKENS_CAP
    {
        return Some("invalid_max_context_tokens");
    }
    None
}

/// Verify artifact size + SHA-256 pin by streaming the file (64 KiB
/// chunks, never whole-file). Returns the actual size on success.
fn verify_artifact(
    artifact_path: &Path,
    expected_size: u64,
    expected_fingerprint: &[u8; 32],
) -> Result<u64, &'static str> {
    match std::fs::metadata(artifact_path) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Err("artifact_not_file"),
        Err(_) => return Err("artifact_not_found"),
    }
    let (digest, size) =
        sha256::hash_file(artifact_path).map_err(|_| "artifact_unreadable")?;
    if expected_size != 0 && size != expected_size {
        return Err("artifact_size_mismatch");
    }
    if &digest != expected_fingerprint {
        return Err("artifact_hash_mismatch");
    }
    Ok(size)
}

fn validate_request_id(request_id: &str) -> Result<(), Refusal> {
    if request_id.is_empty()
        || request_id.len() > MAX_REQUEST_ID_LEN
        || request_id.chars().any(|c| c.is_control())
    {
        return Err(Refusal::new(
            "invalid_request_id",
            "empty, over 128 bytes, or control characters".into(),
        ));
    }
    Ok(())
}

impl<B: Backend + 'static> Adapter<B> {
    pub fn new(backend: B) -> Self {
        Self {
            inner: Arc::new(Inner {
                backend,
                state: Mutex::new(State::default()),
                load_lock: Mutex::new(()),
                generate_gate: Mutex::new(()),
            }),
        }
    }

    pub fn backend(&self) -> &B {
        &self.inner.backend
    }

    /// Handle for cancelling an in-flight request from another thread or
    /// from inside the `on_event` callback (where `&self` is already
    /// borrowed by the running generate).
    pub fn cancel_handle(&self) -> CancelHandle {
        let inner = self.inner.clone();
        CancelHandle {
            cancel: Arc::new(move |request_id: &str| cancel_in(&inner, request_id)),
        }
    }

    pub fn describe_capabilities(&self) -> Capabilities {
        Capabilities {
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            contract_version: "mt-anie.v1".into(),
            model_architectures: SUPPORTED_ARCHITECTURES
                .iter()
                .map(|s| s.to_string())
                .collect(),
            quantization_formats: SUPPORTED_QUANTIZATION_FORMATS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            cpu_only_supported: true,
            gpu_optional: false,
        }
    }

    pub fn health(&self) -> Health {
        Health {
            healthy: self.inner.backend.healthy(),
        }
    }

    pub fn get_hardware_profile(&self) -> HardwareProfile {
        hardware_profile()
    }

    pub fn get_resource_status(&self) -> ResourceStatus {
        let reserved = {
            let state = lock(&self.inner.state);
            state
                .resident
                .as_ref()
                .and_then(|id| state.models.get(id))
                .map(|m| m.artifact_size)
                .unwrap_or(0)
        };
        resource_status(reserved)
    }

    /// Register with artifact pin verification: identity is strictly
    /// validated, then the artifact file is streamed through SHA-256
    /// (64 KiB chunks) and size + digest must match the pin, else typed
    /// refusal, mirroring the catalog rules in engine.proto. The
    /// artifact path, actual size and fingerprint are stored; load
    /// re-verifies them before the model becomes resident, so changing
    /// the file after registration is detected at load time.
    ///
    /// Identity must match the advertised capabilities exactly
    /// (architecture "mt-anie-byte", tokenizer_identity "byte-259",
    /// precision "gguf", max_context_tokens in 1..=16_777_216, non-zero
    /// fingerprint, non-empty model_version) and model_id must be
    /// 1..=128 chars of [a-z0-9._-] starting alphanumeric, with no "..".
    ///
    /// Re-registering a resident model invalidates residency
    /// (resident=None, model not resident) until `load_model` is called
    /// again — the backend may still hold the old artifact, but no
    /// generate can reach it until a fresh load sends the new path.
    pub fn register_model(
        &self,
        model_id: &str,
        identity: ModelIdentity,
        artifact_path: &Path,
        artifact_size_bytes: u64,
    ) -> RegisterOutcome {
        let refuse = |name: &str| RegisterOutcome {
            model_id: model_id.to_string(),
            admitted: false,
            refusal_reason: name.to_string(),
        };
        if !valid_model_id(model_id) {
            return refuse("invalid_model_id");
        }
        if let Some(name) = validate_identity(&identity) {
            return refuse(name);
        }
        let actual_size = match verify_artifact(
            artifact_path,
            artifact_size_bytes,
            &identity.weight_fingerprint,
        ) {
            Ok(size) => size,
            Err(name) => return refuse(name),
        };
        let stored_path = std::fs::canonicalize(artifact_path)
            .unwrap_or_else(|_| artifact_path.to_path_buf());
        let mut state = lock(&self.inner.state);
        state.next_generation += 1;
        let generation = state.next_generation;
        if state.resident.as_deref() == Some(model_id) {
            state.resident = None;
        }
        state.models.insert(
            model_id.to_string(),
            Registered {
                fingerprint: identity.weight_fingerprint,
                identity,
                artifact_path: stored_path,
                artifact_size: actual_size,
                resident: false,
                generation,
            },
        );
        RegisterOutcome {
            model_id: model_id.to_string(),
            admitted: true,
            refusal_reason: String::new(),
        }
    }

    /// Load: re-verify the artifact (size + streaming SHA-256) against
    /// the registration pin, pass the artifact path to the backend, and
    /// only then mark resident. A changed artifact or a backend load
    /// failure leaves the model not resident. Generate does not re-hash
    /// the artifact (that is load-time verification; ProcessBackend
    /// re-verifies the pin itself before any auto-reload after a child
    /// recycle).
    pub fn load_model(&self, model_id: &str) -> Result<bool, Refusal> {
        let _load_guard = lock(&self.inner.load_lock);
        let (path, size, fingerprint, generation) = {
            let state = lock(&self.inner.state);
            let model = state
                .models
                .get(model_id)
                .ok_or_else(|| Refusal::new("unknown_model", model_id.to_string()))?;
            (
                model.artifact_path.clone(),
                model.artifact_size,
                model.fingerprint,
                model.generation,
            )
        };
        if let Err(name) = verify_artifact(&path, size, &fingerprint) {
            self.clear_residency(model_id, generation);
            return Err(Refusal::new(name, model_id.to_string()));
        }
        if let Err(e) = self.inner.backend.load(model_id, &path, size, &fingerprint) {
            self.clear_residency(model_id, generation);
            return Err(e);
        }
        let mut state = lock(&self.inner.state);
        match state.models.get(model_id) {
            Some(model) if model.generation == generation => {}
            _ => {
                return Err(Refusal::new(
                    "model_changed_during_load",
                    model_id.to_string(),
                ));
            }
        }
        for model in state.models.values_mut() {
            model.resident = false;
        }
        if let Some(model) = state.models.get_mut(model_id) {
            model.resident = true;
        }
        state.resident = Some(model_id.to_string());
        Ok(true)
    }

    fn clear_residency(&self, model_id: &str, generation: u64) {
        let mut state = lock(&self.inner.state);
        if let Some(model) = state.models.get_mut(model_id) {
            if model.generation == generation {
                model.resident = false;
            }
        }
        if state.resident.as_deref() == Some(model_id) {
            state.resident = None;
        }
    }

    pub fn unload_model(&self, model_id: &str) -> Result<bool, Refusal> {
        let _load_guard = lock(&self.inner.load_lock);
        let was_resident = {
            let state = lock(&self.inner.state);
            let model = state
                .models
                .get(model_id)
                .ok_or_else(|| Refusal::new("unknown_model", model_id.to_string()))?;
            model.resident
        };
        if !was_resident {
            return Ok(false);
        }
        let backend_result = self.inner.backend.unload(model_id);
        // Residency is cleared whether or not the backend acked: after a
        // failed unload the backend state is unknown (ProcessBackend
        // recycles its child), and no generate may rely on it.
        {
            let mut state = lock(&self.inner.state);
            if let Some(model) = state.models.get_mut(model_id) {
                model.resident = false;
            }
            if state.resident.as_deref() == Some(model_id) {
                state.resident = None;
            }
        }
        backend_result?;
        Ok(true)
    }

    fn resolve_model(state: &State, model_id: &str) -> Result<(String, u32), Refusal> {
        if model_id.is_empty() {
            let resident = state
                .resident
                .clone()
                .ok_or_else(|| Refusal::new("no_resident_model", String::new()))?;
            let max_context = state
                .models
                .get(&resident)
                .map(|m| m.identity.max_context_tokens)
                .unwrap_or(0);
            return Ok((resident, max_context));
        }
        match state.models.get(model_id) {
            Some(m) if m.resident => Ok((model_id.to_string(), m.identity.max_context_tokens)),
            Some(_) => Err(Refusal::new("model_not_resident", model_id.to_string())),
            None => Err(Refusal::new("unknown_model", model_id.to_string())),
        }
    }

    fn set_state(&self, request_id: &str, new_state: RequestState) {
        lock(&self.inner.state)
            .states
            .insert(request_id.to_string(), new_state);
    }

    /// Consume a request_id synchronously, before the generate itself
    /// runs (possibly on another thread). The JSON-lines server calls
    /// this on its reading thread before spawning the generate thread,
    /// so a `cancel_request` sent immediately after the generate line
    /// always finds the request registered and is accepted, instead of
    /// racing the spawned thread's registration and being refused
    /// while the request then executes anyway.
    ///
    /// After reserving, the caller MUST run `generate_stream` (or
    /// `generate`) with the same id exactly once; it adopts the
    /// reservation. Reserving an already-known id is
    /// `duplicate_request_id`; an invalid id is refused without
    /// consuming anything.
    pub fn reserve_request(&self, request_id: &str) -> Result<(), Refusal> {
        validate_request_id(request_id)?;
        let mut state = lock(&self.inner.state);
        if state.states.contains_key(request_id) {
            return Err(Refusal::new(
                "duplicate_request_id",
                request_id.to_string(),
            ));
        }
        state
            .states
            .insert(request_id.to_string(), RequestState::Submitted);
        state
            .cancel_flags
            .insert(request_id.to_string(), Arc::new(AtomicBool::new(false)));
        state.reserved.insert(request_id.to_string());
        Ok(())
    }

    /// Streaming generate. Token events are forwarded as they commit;
    /// exactly one final event with `finished=true` is emitted (also on
    /// failure, with finish_reason="failed", before the Err is returned).
    ///
    /// The `on_event` callback may cancel via `cancel_handle()` and may
    /// query status/health/tokenize, but must not call generate, load or
    /// unload reentrantly (they would block behind this generation).
    ///
    /// A deadline that has already passed at submission returns a
    /// cancelled response (empty tokens, state Cancelled), not an error.
    /// Backend output is validated here as well as in ProcessBackend:
    /// token ids >= 259, more tokens than max_new_tokens, events for a
    /// different request_id, or a finish_reason outside
    /// stop|length|cancelled|failed are `backend_protocol_violation`;
    /// finish_reason="failed" is `backend_failed`. Both set state Failed.
    pub fn generate_stream(
        &self,
        request: &GenerateRequest,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<GenerateResponse, Refusal> {
        validate_request_id(&request.request_id)?;

        // Consume the id atomically: duplicates (in-flight or terminal)
        // are refused and never rerun. A prior `reserve_request` for
        // this id is adopted (its cancel flag may already be set by an
        // immediate cancel, which is then honored below).
        let cancel_flag = {
            let mut state = lock(&self.inner.state);
            if state.reserved.remove(&request.request_id) {
                match state.cancel_flags.get(&request.request_id) {
                    Some(flag) => flag.clone(),
                    None => {
                        let flag = Arc::new(AtomicBool::new(false));
                        state
                            .cancel_flags
                            .insert(request.request_id.clone(), flag.clone());
                        flag
                    }
                }
            } else if state.states.contains_key(&request.request_id) {
                return Err(Refusal::new(
                    "duplicate_request_id",
                    request.request_id.clone(),
                ));
            } else {
                state
                    .states
                    .insert(request.request_id.clone(), RequestState::Submitted);
                let flag = Arc::new(AtomicBool::new(false));
                state
                    .cancel_flags
                    .insert(request.request_id.clone(), flag.clone());
                flag
            }
        };

        let resolved = match self.validate_request(request) {
            Ok(resolved) => resolved,
            Err(e) => {
                self.set_state(&request.request_id, RequestState::Failed);
                return Err(e);
            }
        };

        let deadline_passed =
            request.deadline_unix_ms > 0 && now_unix_ms() >= request.deadline_unix_ms;
        if deadline_passed || cancel_flag.load(Ordering::SeqCst) {
            self.set_state(&request.request_id, RequestState::Cancelled);
            on_event(GenerateEvent {
                request_id: request.request_id.clone(),
                token_id: 0,
                finished: true,
                finish_reason: "cancelled".into(),
            });
            return Ok(GenerateResponse {
                request_id: request.request_id.clone(),
                token_ids: Vec::new(),
                finish_reason: "cancelled".into(),
            });
        }

        // Queue behind any running generation, honoring deadline and
        // cancellation while queued: a queued request that expires or
        // is cancelled returns cancelled promptly and never reaches
        // the backend.
        self.set_state(&request.request_id, RequestState::Queued);
        let _gate = loop {
            match self.inner.generate_gate.try_lock() {
                Ok(guard) => break guard,
                Err(std::sync::TryLockError::WouldBlock) => {
                    let expired = request.deadline_unix_ms > 0
                        && now_unix_ms() >= request.deadline_unix_ms;
                    if expired || cancel_flag.load(Ordering::SeqCst) {
                        self.set_state(&request.request_id, RequestState::Cancelled);
                        on_event(GenerateEvent {
                            request_id: request.request_id.clone(),
                            token_id: 0,
                            finished: true,
                            finish_reason: "cancelled".into(),
                        });
                        return Ok(GenerateResponse {
                            request_id: request.request_id.clone(),
                            token_ids: Vec::new(),
                            finish_reason: "cancelled".into(),
                        });
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
            }
        };
        // The model may have been unloaded/replaced while queued.
        {
            let state = lock(&self.inner.state);
            let still_resident = state
                .models
                .get(&resolved)
                .map(|m| m.resident)
                .unwrap_or(false);
            if !still_resident {
                drop(state);
                self.set_state(&request.request_id, RequestState::Failed);
                on_event(GenerateEvent {
                    request_id: request.request_id.clone(),
                    token_id: 0,
                    finished: true,
                    finish_reason: "failed".into(),
                });
                return Err(Refusal::new("model_not_resident", resolved));
            }
        }
        if cancel_flag.load(Ordering::SeqCst)
            || (request.deadline_unix_ms > 0 && now_unix_ms() >= request.deadline_unix_ms)
        {
            self.set_state(&request.request_id, RequestState::Cancelled);
            on_event(GenerateEvent {
                request_id: request.request_id.clone(),
                token_id: 0,
                finished: true,
                finish_reason: "cancelled".into(),
            });
            return Ok(GenerateResponse {
                request_id: request.request_id.clone(),
                token_ids: Vec::new(),
                finish_reason: "cancelled".into(),
            });
        }

        self.set_state(&request.request_id, RequestState::Decode);
        let mut backend_request = request.clone();
        backend_request.model_id = resolved;

        let violation: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let violation_flag = Arc::new(AtomicBool::new(false));
        let deadline = request.deadline_unix_ms;
        let flag_for_cancelled = cancel_flag.clone();
        let violation_for_cancelled = violation_flag.clone();
        let cancelled = move || {
            flag_for_cancelled.load(Ordering::SeqCst)
                || violation_for_cancelled.load(Ordering::SeqCst)
                || (deadline > 0 && now_unix_ms() >= deadline)
        };

        let mut token_ids: Vec<u32> = Vec::new();
        let max_new = request.max_new_tokens;
        let expected_id = request.request_id.clone();
        let violation_for_collect = violation.clone();
        let violation_flag_for_collect = violation_flag.clone();
        let mut collect = |event: GenerateEvent| {
            let problem = if event.request_id != expected_id {
                Some(format!(
                    "backend event for wrong request_id {:?}",
                    event.request_id
                ))
            } else if event.finished {
                Some("backend sent finished event via token callback".into())
            } else if event.token_id >= BYTE_VOCAB {
                Some(format!("backend token_id {} >= {BYTE_VOCAB}", event.token_id))
            } else if token_ids.len() as u64 >= max_new as u64 {
                Some(format!(
                    "backend emitted more than max_new_tokens={max_new}"
                ))
            } else {
                None
            };
            match problem {
                Some(detail) => {
                    let mut slot = lock(&violation_for_collect);
                    if slot.is_none() {
                        *slot = Some(detail);
                    }
                    violation_flag_for_collect.store(true, Ordering::SeqCst);
                }
                None => {
                    token_ids.push(event.token_id);
                    on_event(event);
                }
            }
        };

        let finish = self
            .inner
            .backend
            .generate(&backend_request, &cancelled, &mut collect);
        drop(collect);

        let violation_detail = lock(&violation).clone();
        if let Some(detail) = violation_detail {
            self.set_state(&request.request_id, RequestState::Failed);
            on_event(GenerateEvent {
                request_id: request.request_id.clone(),
                token_id: 0,
                finished: true,
                finish_reason: "failed".into(),
            });
            return Err(Refusal::new("backend_protocol_violation", detail));
        }

        match finish {
            Ok(reason) if reason == "stop" || reason == "length" || reason == "cancelled" => {
                let state = if reason == "cancelled" {
                    RequestState::Cancelled
                } else {
                    RequestState::Completed
                };
                self.set_state(&request.request_id, state);
                on_event(GenerateEvent {
                    request_id: request.request_id.clone(),
                    token_id: 0,
                    finished: true,
                    finish_reason: reason.clone(),
                });
                Ok(GenerateResponse {
                    request_id: request.request_id.clone(),
                    token_ids,
                    finish_reason: reason,
                })
            }
            Ok(reason) if reason == "failed" => {
                self.set_state(&request.request_id, RequestState::Failed);
                on_event(GenerateEvent {
                    request_id: request.request_id.clone(),
                    token_id: 0,
                    finished: true,
                    finish_reason: "failed".into(),
                });
                Err(Refusal::new(
                    "backend_failed",
                    "backend reported finish_reason=failed".into(),
                ))
            }
            Ok(other) => {
                self.set_state(&request.request_id, RequestState::Failed);
                on_event(GenerateEvent {
                    request_id: request.request_id.clone(),
                    token_id: 0,
                    finished: true,
                    finish_reason: "failed".into(),
                });
                Err(Refusal::new(
                    "backend_protocol_violation",
                    format!("unknown finish_reason {other:?}"),
                ))
            }
            Err(e) => {
                self.set_state(&request.request_id, RequestState::Failed);
                on_event(GenerateEvent {
                    request_id: request.request_id.clone(),
                    token_id: 0,
                    finished: true,
                    finish_reason: "failed".into(),
                });
                Err(e)
            }
        }
    }

    /// Shape + residency + context validation. Runs before the backend is
    /// touched; every refusal here still consumes the request_id.
    fn validate_request(&self, request: &GenerateRequest) -> Result<String, Refusal> {
        let sampling = &request.sampling;
        if !sampling.temperature.is_finite()
            || sampling.temperature < 0.0
            || sampling.temperature > MAX_TEMPERATURE
        {
            return Err(Refusal::new(
                "invalid_sampling",
                format!("temperature {} not finite in [0, {MAX_TEMPERATURE}]", sampling.temperature),
            ));
        }
        if !sampling.top_p.is_finite() || !(0.0..=1.0).contains(&sampling.top_p) {
            return Err(Refusal::new(
                "invalid_sampling",
                format!("top_p {} not finite in [0, 1]", sampling.top_p),
            ));
        }
        if sampling.top_k > BYTE_VOCAB {
            return Err(Refusal::new(
                "invalid_sampling",
                format!("top_k {} exceeds vocab {BYTE_VOCAB}", sampling.top_k),
            ));
        }
        if request.max_new_tokens == 0 {
            return Err(Refusal::new(
                "invalid_max_new_tokens",
                "max_new_tokens must be > 0".into(),
            ));
        }
        if request.stop_token_ids.len() > BYTE_VOCAB as usize {
            return Err(Refusal::new(
                "invalid_stop_token_ids",
                "more stop tokens than vocab".into(),
            ));
        }
        if request.stop_token_ids.iter().any(|t| *t >= BYTE_VOCAB) {
            return Err(Refusal::new(
                "token_out_of_vocab",
                "stop token >= 259".into(),
            ));
        }
        if request.security_scope.len() > MAX_SECURITY_SCOPE_LEN
            || request.security_scope.chars().any(|c| c.is_control())
        {
            return Err(Refusal::new(
                "invalid_security_scope",
                "over 256 bytes or control characters".into(),
            ));
        }
        if request.deadline_unix_ms < 0 {
            return Err(Refusal::new(
                "invalid_deadline",
                "deadline_unix_ms must be >= 0 (0 = no deadline)".into(),
            ));
        }
        let (model_id, max_context) = {
            let state = lock(&self.inner.state);
            Self::resolve_model(&state, &request.model_id)?
        };
        if request.prompt_token_ids.iter().any(|t| *t >= BYTE_VOCAB) {
            return Err(Refusal::new(
                "token_out_of_vocab",
                "prompt token >= 259".into(),
            ));
        }
        let needed = request
            .prompt_token_ids
            .len()
            .checked_add(request.max_new_tokens as usize);
        match needed {
            Some(total) if total <= max_context as usize => Ok(model_id),
            _ => Err(Refusal::new(
                "context_overflow",
                format!(
                    "prompt {} + reserved {} > context {}",
                    request.prompt_token_ids.len(),
                    request.max_new_tokens,
                    max_context
                ),
            )),
        }
    }

    pub fn generate(&self, request: &GenerateRequest) -> Result<GenerateResponse, Refusal> {
        self.generate_stream(request, &mut |_| {})
    }

    /// Cancel an in-flight request. Unknown or terminal ids return
    /// false; there is no pre-cancellation of not-yet-submitted ids.
    /// Safe to call from another thread while generate runs; for the
    /// `on_event` callback use `cancel_handle()`.
    pub fn cancel_request(&self, request_id: &str) -> bool {
        cancel_in(&self.inner, request_id)
    }

    pub fn request_status(&self, request_id: &str) -> RequestState {
        lock(&self.inner.state)
            .states
            .get(request_id)
            .copied()
            .unwrap_or(RequestState::OutcomeUnknown)
    }

    /// Exact byte tokenization; bounded at 1 MiB per proto.
    pub fn tokenize(&self, model_id: &str, text: &str) -> Result<(Vec<u32>, String), Refusal> {
        let resolved = {
            let state = lock(&self.inner.state);
            Self::resolve_model(&state, model_id)?.0
        };
        if text.len() > 1024 * 1024 {
            return Err(Refusal::new("text_too_large", "over 1 MiB".into()));
        }
        Ok((
            text.as_bytes().iter().map(|b| *b as u32).collect(),
            resolved,
        ))
    }

    pub fn detokenize(
        &self,
        model_id: &str,
        token_ids: &[u32],
    ) -> Result<(String, String), Refusal> {
        let resolved = {
            let state = lock(&self.inner.state);
            Self::resolve_model(&state, model_id)?.0
        };
        let mut bytes = Vec::new();
        for t in token_ids {
            match *t {
                0..=255 => bytes.push(*t as u8),
                BOS | EOS | PAD => {} // special tokens render empty
                _ => {
                    return Err(Refusal::new(
                        "token_out_of_vocab",
                        format!("token {t} >= 259"),
                    ))
                }
            }
        }
        Ok((String::from_utf8_lossy(&bytes).into_owned(), resolved))
    }
}

// ---- Hardware / resource probing (Linux /proc + cgroup v2) ----

fn parse_meminfo(text: &str) -> (u64, u64) {
    let mut total = 0u64;
    let mut available = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(value)) = (parts.next(), parts.next()) else {
            continue;
        };
        // Values are in kB (KiB) in /proc/meminfo.
        let kib: u64 = value.parse().unwrap_or(0);
        match key {
            "MemTotal:" => total = kib.saturating_mul(1024),
            "MemAvailable:" => available = kib.saturating_mul(1024),
            _ => {}
        }
    }
    (total, available)
}

fn meminfo() -> (u64, u64) {
    std::fs::read_to_string("/proc/meminfo")
        .map(|text| parse_meminfo(&text))
        .unwrap_or((0, 0))
}

fn cgroup_memory_limit() -> u64 {
    // cgroup v2: "max" means unlimited; report 0 = unknown/unlimited.
    if let Ok(text) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let text = text.trim();
        if text != "max" {
            if let Ok(value) = text.parse::<u64>() {
                return value;
            }
        }
    }
    0
}

const KNOWN_CPU_FEATURES: &[&str] = &[
    "avx", "avx2", "avx512f", "fma", "bmi2", "sse4_2", "neon", "asimd", "fp", "sve",
];

fn parse_cpu_features(text: &str) -> Vec<String> {
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("flags") || lower.starts_with("features") {
            if let Some((_, rest)) = line.split_once(':') {
                let present: Vec<&str> = rest.split_whitespace().collect();
                return KNOWN_CPU_FEATURES
                    .iter()
                    .filter(|f| present.contains(f))
                    .map(|f| f.to_string())
                    .collect();
            }
        }
    }
    Vec::new()
}

fn cpu_tier(logical_cores: u32, features: &[String]) -> String {
    let has = |name: &str| features.iter().any(|f| f == name);
    if logical_cores >= 16 || has("avx512f") || has("sve") {
        "high".into()
    } else if logical_cores >= 8 || has("avx2") {
        "medium".into()
    } else if logical_cores >= 4 {
        "low-medium".into()
    } else {
        "low".into()
    }
}

fn hardware_profile() -> HardwareProfile {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(0);
    let (total_ram_bytes, available_ram_bytes) = meminfo();
    let cpu_features = std::fs::read_to_string("/proc/cpuinfo")
        .map(|text| parse_cpu_features(&text))
        .unwrap_or_default();
    HardwareProfile {
        architecture: std::env::consts::ARCH.to_string(),
        logical_cores,
        total_ram_bytes,
        available_ram_bytes,
        memory_limit_bytes: cgroup_memory_limit(),
        cpu_tier: cpu_tier(logical_cores, &cpu_features),
        cpu_features,
    }
}

fn resource_status(reserved_bytes: u64) -> ResourceStatus {
    let (total_ram, mem_available) = meminfo();
    let limit = cgroup_memory_limit();
    let capacity_bytes = if limit > 0 { limit } else { total_ram };
    let available_bytes = if capacity_bytes > 0 {
        mem_available.min(capacity_bytes)
    } else {
        mem_available
    };
    ResourceStatus {
        capacity_bytes,
        headroom_bytes: available_bytes.saturating_sub(reserved_bytes),
        reserved_bytes,
        committed_bytes: reserved_bytes,
        reclaimable_bytes: 0,
        available_bytes,
    }
}

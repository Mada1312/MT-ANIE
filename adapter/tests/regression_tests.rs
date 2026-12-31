//! Regression tests for the confirmed adapter defects (2026-12-30 review):
//! in-flight cancellation, stream frame isolation, child output
//! validation, artifact change detection, request-id lifecycle, streaming
//! SHA-256, strict identity/sampling validation, hardware/resource RPCs,
//! and strict JSON. Each test names the defect it pins down.

use mt_anie_model_adapter::json::{self, Value};
use mt_anie_model_adapter::sha256::{hash_file, sha256, Sha256};
use mt_anie_model_adapter::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

static COUNTER: AtomicU64 = AtomicU64::new(0);

type IdentityCase = (Box<dyn Fn(&mut ModelIdentity)>, &'static str);
type RequestCase = (Box<dyn Fn(&mut GenerateRequest)>, &'static str);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "mt-anie-adapter-regression-{tag}-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn artifact(tag: &str, data: &[u8]) -> PathBuf {
    let path = temp_dir(tag).join("model.gguf");
    std::fs::write(&path, data).unwrap();
    path
}

fn identity(data: &[u8]) -> ModelIdentity {
    ModelIdentity {
        architecture: "mt-anie-byte".into(),
        model_version: "test".into(),
        weight_fingerprint: sha256(data),
        tokenizer_identity: "byte-259".into(),
        precision: "gguf".into(),
        max_context_tokens: 32768,
    }
}

fn request(id: &str, max_new: u32) -> GenerateRequest {
    GenerateRequest {
        request_id: id.into(),
        model_id: String::new(),
        prompt_token_ids: vec![72, 105],
        max_new_tokens: max_new,
        sampling: SamplingParams::default(),
        stop_token_ids: vec![],
        deadline_unix_ms: 0,
        security_scope: String::new(),
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
}

fn mock_adapter(tokens: Vec<u32>) -> Adapter<MockBackend> {
    let data = b"x";
    let path = artifact("mock", data);
    let adapter = Adapter::new(MockBackend::new(tokens));
    assert!(adapter.register_model("m", identity(data), &path, 0).admitted);
    adapter.load_model("m").unwrap();
    adapter
}

/// Python shim implementing the ProcessBackend protocol, with defect
/// modes selected by argv[1]. argv[2] is an optional state-file path used
/// to change behavior across child respawns.
const SHIM: &str = r#"
import sys, json, os, time, subprocess
mode = sys.argv[1]
state = sys.argv[2] if len(sys.argv) > 2 else ""
def emit(o):
    print(json.dumps(o), flush=True)
def good(rid):
    emit({"request_id": rid, "token_id": 65})
    emit({"request_id": rid, "token_id": 66})
    emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
for line in sys.stdin:
    o = json.loads(line)
    if "load_model" in o:
        if mode == "deaf":
            emit({"loaded": True, "model_id": o["load_model"], "op_id": o.get("op_id")})
            time.sleep(30)  # stop reading stdin entirely
            continue
        if mode == "dup_ack":
            # Stale ack from an earlier operation, then the real refusal.
            emit({"loaded": True, "model_id": o["load_model"], "op_id": "op-stale"})
            emit({"loaded": False, "model_id": o["load_model"], "op_id": o.get("op_id"), "error": "refused"})
            continue
        if mode == "spew":
            emit({"loaded": True, "model_id": o["load_model"], "op_id": o.get("op_id")})
            block = ('{"request_id": "spew", "token_id": 65}\n' * 2000).encode()
            for i in range(250):
                os.write(1, block)
            open(state, "w").write("done")
            continue
        if mode == "reload_slow":
            if os.path.exists(state):
                time.sleep(3)
            else:
                open(state, "w").write("x")
            emit({"loaded": True, "model_id": o["load_model"], "op_id": o.get("op_id")})
            continue
        if mode == "slow_pid":
            with open(state, "a") as f:
                f.write(str(os.getpid()) + "\n")
        if mode == "load_timeout_once" and not os.path.exists(state):
            open(state, "w").write("x")
            continue
        if mode == "load_refuse":
            emit({"loaded": False, "model_id": o["load_model"], "op_id": o.get("op_id"), "error": "nope"})
            continue
        ok = os.path.exists(o.get("artifact_path", ""))
        ack = {"loaded": ok, "model_id": o["load_model"], "op_id": o.get("op_id")}
        if not ok:
            ack["error"] = "artifact_path missing"
        emit(ack)
    elif "unload_model" in o:
        emit({"unloaded": True, "model_id": o["unload_model"], "op_id": o.get("op_id")})
    elif "cancel" in o:
        if mode == "cancel_emits_stale":
            emit({"request_id": o["cancel"], "finished": True, "finish_reason": "cancelled"})
    elif "request_id" in o:
        rid = o["request_id"]
        bad = rid.startswith("bad")
        if mode == "grandchild":
            gc = subprocess.Popen(["sleep", "30"])
            open(state, "w").write(str(gc.pid))
            emit({"request_id": rid, "token_id": 65})
            time.sleep(30)
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif mode == "slow_pid" and os.path.exists(state) and len(open(state).read().split()) > 1:
            good(rid)
        elif mode in ("slow", "slow_pid"):
            emit({"request_id": rid, "token_id": 65})
            time.sleep(30)
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif mode == "silent":
            time.sleep(30)
        elif mode == "leftover":
            if not os.path.exists(state):
                open(state, "w").write("x")
                emit({"request_id": rid, "token_id": 65})
                time.sleep(30)
                emit({"request_id": rid, "token_id": 99})
                emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
            else:
                emit({"request_id": rid, "token_id": 66})
                emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif mode == "mismatch":
            emit({"request_id": "other", "token_id": 99})
            emit({"request_id": rid, "token_id": 66})
            emit({"request_id": "other", "finished": True, "finish_reason": "stop"})
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif bad and mode in ("bad_token", "reload_slow"):
            emit({"request_id": rid, "token_id": 259})
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif bad and mode == "bad_token_never":
            emit({"request_id": rid, "token_id": 259})
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif bad and mode == "excess":
            for t in (65, 66, 67):
                emit({"request_id": rid, "token_id": t})
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif bad and mode == "finished_false":
            emit({"request_id": rid, "finished": False})
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif bad and mode == "error_finished":
            emit({"request_id": rid, "error": "finished: boom"})
        elif bad and mode == "bad_reason":
            emit({"request_id": rid, "finished": True, "finish_reason": "exploded"})
        elif bad and mode == "failed_reason":
            emit({"request_id": rid, "token_id": 65})
            emit({"request_id": rid, "finished": True, "finish_reason": "failed"})
        elif bad and mode == "malformed":
            print("not json {", flush=True)
        elif bad and mode == "missing_rid":
            emit({"token_id": 65})
            emit({"request_id": rid, "finished": True, "finish_reason": "stop"})
        elif bad and mode == "unknown_key":
            emit({"request_id": rid, "token_id": 65, "surprise": 1})
        else:
            good(rid)
"#;

fn process_backend(mode: &str, state: Option<&PathBuf>) -> ProcessBackend {
    let state_arg = state.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    ProcessBackend::spawn("python3", &["-c", SHIM, mode, &state_arg]).unwrap()
}

fn process_adapter(mode: &str) -> Adapter<ProcessBackend> {
    let data = b"x";
    let path = artifact(mode, data);
    let adapter = Adapter::new(process_backend(mode, None));
    assert!(adapter.register_model("m", identity(data), &path, 0).admitted);
    adapter.load_model("m").unwrap();
    adapter
}

// ---- Defect 1: in-flight cancellation ----

#[test]
fn adapter_and_cancel_handle_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Adapter<MockBackend>>();
    assert_send_sync::<Adapter<ProcessBackend>>();
    assert_send_sync::<CancelHandle>();
}

#[test]
fn auto_reload_after_recycle_reverifies_artifact_pin() {
    // After a protocol violation recycles the child, the next generate
    // auto-reloads the stored artifact path into the respawned child.
    // If the artifact changed since load, that reload must refuse
    // instead of silently loading different bytes.
    let data = b"0123456789abcdef";
    let path = artifact("autoreload-pin", data);
    let adapter = Adapter::new(process_backend("bad_token", None));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    assert_eq!(
        adapter.generate(&request("bad-1", 2)).unwrap_err().name,
        "backend_protocol_violation"
    );
    std::fs::write(&path, b"fedcba9876543210").unwrap();
    assert_eq!(
        adapter.generate(&request("good-1", 4)).unwrap_err().name,
        "artifact_hash_mismatch"
    );
    std::fs::write(&path, data).unwrap();
    let response = adapter.generate(&request("good-2", 4)).unwrap();
    assert_eq!(response.token_ids, vec![65, 66]);
}

#[test]
fn cancel_from_on_event_callback() {
    let adapter = mock_adapter(vec![65; 10]);
    let handle = adapter.cancel_handle();
    let mut events = Vec::new();
    let mut cancelled_once = false;
    let response = adapter
        .generate_stream(&request("cb-1", 10), &mut |event| {
            if !event.finished && !cancelled_once {
                cancelled_once = true;
                // The generate holds &self; the handle is the way in.
                assert!(handle.cancel("cb-1"));
            }
            events.push(event);
        })
        .unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    assert_eq!(response.token_ids, vec![65]);
    assert_eq!(adapter.request_status("cb-1"), RequestState::Cancelled);
    assert!(events.last().unwrap().finished);
}

#[test]
fn cancel_from_other_thread_mock() {
    let data = b"x";
    let path = artifact("cancel-thread", data);
    let adapter = Arc::new(Adapter::new(
        MockBackend::new(vec![65; 100]).with_delay(Duration::from_millis(20)),
    ));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let handle = adapter.cancel_handle();
    let worker_adapter = adapter.clone();
    let worker = std::thread::spawn(move || worker_adapter.generate(&request("slow-1", 100)));
    generation::wait_state(&adapter, "slow-1", RequestState::Decode);
    assert_eq!(adapter.request_status("slow-1"), RequestState::Decode);
    assert!(handle.cancel("slow-1"));
    let response = worker.join().unwrap().unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    assert!(response.token_ids.len() < 100);
    assert_eq!(adapter.request_status("slow-1"), RequestState::Cancelled);
    // Terminal now: further cancels are refused.
    assert!(!handle.cancel("slow-1"));
}

#[test]
fn cancel_process_backend_from_other_thread() {
    let data = b"x";
    let path = artifact("cancel-proc", data);
    let adapter = Arc::new(Adapter::new(process_backend("slow", None)));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let handle = adapter.cancel_handle();
    let worker_adapter = adapter.clone();
    let worker = std::thread::spawn(move || worker_adapter.generate(&request("proc-slow", 10)));
    std::thread::sleep(Duration::from_millis(300));
    let started = Instant::now();
    assert!(handle.cancel("proc-slow"));
    let response = worker.join().unwrap().unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "cancel took {:?}",
        started.elapsed()
    );
    assert_eq!(response.finish_reason, "cancelled");
    assert_eq!(response.token_ids, vec![65]);
    assert_eq!(adapter.request_status("proc-slow"), RequestState::Cancelled);
}

// ---- Defect 2: stream frame isolation ----

#[test]
fn frame_isolation_after_deadline_recycle() {
    let dir = temp_dir("leftover");
    let state = dir.join("state");
    let data = b"x";
    let path = dir.join("model.gguf");
    std::fs::write(&path, data).unwrap();
    let adapter = Adapter::new(process_backend("leftover", Some(&state)));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();

    let mut req = request("left-1", 4);
    req.deadline_unix_ms = now_ms() + 400;
    let response = adapter.generate(&req).unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    assert_eq!(response.token_ids, vec![65]);
    assert_eq!(adapter.request_status("left-1"), RequestState::Cancelled);

    // The previous child's leftover token (99) must not leak into the
    // next request: the child was recycled and respawned (state file
    // now exists, so the new child emits only 66), and the stored load
    // line was re-sent automatically.
    let started = Instant::now();
    let response = adapter.generate(&request("left-2", 4)).unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "next request waited on the recycled child: {:?}",
        started.elapsed()
    );
    assert_eq!(response.token_ids, vec![66]);
    assert_eq!(response.finish_reason, "stop");
}

#[test]
fn mismatched_frames_are_ignored() {
    let adapter = process_adapter("mismatch");
    let response = adapter.generate(&request("mm-1", 4)).unwrap();
    assert_eq!(response.token_ids, vec![66]);
    assert_eq!(response.finish_reason, "stop");
}

#[test]
fn silent_child_deadline_returns_promptly() {
    let adapter = process_adapter("silent");
    let mut req = request("silent-1", 4);
    req.deadline_unix_ms = now_ms() + 300;
    let started = Instant::now();
    let response = adapter.generate(&req).unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "silent child blocked for {:?}",
        started.elapsed()
    );
    assert_eq!(response.finish_reason, "cancelled");
    assert!(response.token_ids.is_empty());
    assert_eq!(adapter.request_status("silent-1"), RequestState::Cancelled);
}

// ---- Defect 3: child output validation ----

#[test]
fn child_output_validation_and_recycle() {
    let cases = [
        ("bad_token", "backend_protocol_violation"),
        ("excess", "backend_protocol_violation"),
        ("finished_false", "backend_protocol_violation"),
        ("error_finished", "backend_failed"),
        ("bad_reason", "backend_protocol_violation"),
        ("failed_reason", "backend_failed"),
        ("malformed", "backend_protocol_violation"),
        ("missing_rid", "backend_protocol_violation"),
        ("unknown_key", "backend_protocol_violation"),
    ];
    for (mode, expected) in cases {
        let adapter = process_adapter(mode);
        let err = adapter.generate(&request("bad-1", 2)).unwrap_err();
        assert_eq!(err.name, expected, "mode {mode}: {err:?}");
        assert_eq!(
            adapter.request_status("bad-1"),
            RequestState::Failed,
            "mode {mode}"
        );
        // Child was recycled; the next request on a fresh child works
        // (and residency was restored by re-sending the load line).
        let response = adapter.generate(&request("good-1", 4)).unwrap();
        assert_eq!(response.token_ids, vec![65, 66], "mode {mode}");
        assert_eq!(response.finish_reason, "stop", "mode {mode}");
    }
}

struct ScriptedBackend {
    tokens: Vec<u32>,
    reason: String,
}

impl Backend for ScriptedBackend {
    fn generate(
        &self,
        request: &GenerateRequest,
        _cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal> {
        for token in &self.tokens {
            on_event(GenerateEvent {
                request_id: request.request_id.clone(),
                token_id: *token,
                finished: false,
                finish_reason: String::new(),
            });
        }
        Ok(self.reason.clone())
    }
}

#[test]
fn adapter_validates_any_backend_output() {
    let data = b"x";
    let path = artifact("scripted", data);
    let make = |tokens: Vec<u32>, reason: &str| {
        let adapter = Adapter::new(ScriptedBackend {
            tokens,
            reason: reason.into(),
        });
        adapter.register_model("m", identity(data), &path, 0);
        adapter.load_model("m").unwrap();
        adapter
    };

    // Out-of-vocab token from the backend: suppressed, typed violation.
    let adapter = make(vec![65, 300], "stop");
    let mut events = Vec::new();
    let err = adapter
        .generate_stream(&request("v1", 4), &mut |e| events.push(e))
        .unwrap_err();
    assert_eq!(err.name, "backend_protocol_violation");
    assert_eq!(adapter.request_status("v1"), RequestState::Failed);
    let forwarded: Vec<u32> = events.iter().filter(|e| !e.finished).map(|e| e.token_id).collect();
    assert_eq!(forwarded, vec![65]);
    assert_eq!(events.last().unwrap().finish_reason, "failed");

    // Backend ignoring max_new_tokens.
    let adapter = make(vec![1, 2, 3], "stop");
    let err = adapter.generate(&request("v2", 2)).unwrap_err();
    assert_eq!(err.name, "backend_protocol_violation");

    // Unknown finish_reason is not completion.
    let adapter = make(vec![65], "exploded");
    let err = adapter.generate(&request("v3", 4)).unwrap_err();
    assert_eq!(err.name, "backend_protocol_violation");
    assert_eq!(adapter.request_status("v3"), RequestState::Failed);

    // finish_reason=failed is an error, state Failed (not Completed).
    let adapter = make(vec![65], "failed");
    let err = adapter.generate(&request("v4", 4)).unwrap_err();
    assert_eq!(err.name, "backend_failed");
    assert_eq!(adapter.request_status("v4"), RequestState::Failed);
}

// ---- Defect 4: artifact change after registration / load path ----

#[test]
fn artifact_change_after_registration_detected_at_load() {
    let data = b"0123456789abcdef";
    let path = artifact("changed", data);
    let adapter = Adapter::new(MockBackend::new(vec![65]));
    assert!(adapter.register_model("m", identity(data), &path, 0).admitted);

    // Same size, different bytes: hash pin catches it at load.
    std::fs::write(&path, b"fedcba9876543210").unwrap();
    assert_eq!(adapter.load_model("m").unwrap_err().name, "artifact_hash_mismatch");
    assert_eq!(adapter.generate(&request("c1", 1)).unwrap_err().name, "no_resident_model");

    // Restored: load succeeds and the backend received the artifact path.
    std::fs::write(&path, data).unwrap();
    assert!(adapter.load_model("m").unwrap());
    let loaded = adapter.backend().loaded();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].1, std::fs::canonicalize(&path).unwrap());

    // Size change after registration: size pin catches it at load.
    adapter.unload_model("m").unwrap();
    std::fs::write(&path, b"0123456789abcdef!").unwrap();
    assert_eq!(adapter.load_model("m").unwrap_err().name, "artifact_size_mismatch");

    // Missing file at load.
    std::fs::remove_file(&path).unwrap();
    assert_eq!(adapter.load_model("m").unwrap_err().name, "artifact_not_found");
}

#[test]
fn load_ack_timeout_and_recovery() {
    let dir = temp_dir("load-timeout");
    let state = dir.join("state");
    let data = b"x";
    let path = dir.join("model.gguf");
    std::fs::write(&path, data).unwrap();
    let backend = process_backend("load_timeout_once", Some(&state))
        .with_load_ack_timeout(Duration::from_millis(200));
    let adapter = Adapter::new(backend);
    adapter.register_model("m", identity(data), &path, 0);
    let started = Instant::now();
    let err = adapter.load_model("m").unwrap_err();
    assert_eq!(err.name, "backend_load_timeout");
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(adapter.generate(&request("lt-1", 1)).unwrap_err().name, "no_resident_model");
    // Child was recycled; the respawned child acks (state file exists).
    assert!(adapter.load_model("m").unwrap());
    let response = adapter.generate(&request("lt-2", 4)).unwrap();
    assert_eq!(response.token_ids, vec![65, 66]);
}

#[test]
fn load_refused_by_child() {
    let data = b"x";
    let path = artifact("load-refuse", data);
    let adapter = Adapter::new(process_backend("load_refuse", None));
    adapter.register_model("m", identity(data), &path, 0);
    let err = adapter.load_model("m").unwrap_err();
    assert_eq!(err.name, "backend_load_failed");
    assert_eq!(err.detail, "nope");
    assert_eq!(adapter.generate(&request("lr-1", 1)).unwrap_err().name, "no_resident_model");
}

#[test]
fn reregister_resident_invalidates_residency() {
    let data = b"x";
    let path = artifact("reregister", data);
    let adapter = Adapter::new(MockBackend::new(vec![65]));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    assert!(adapter.generate(&request("rr-1", 1)).is_ok());

    assert!(adapter.register_model("m", identity(data), &path, 0).admitted);
    let mut req = request("rr-2", 1);
    assert_eq!(adapter.generate(&req).unwrap_err().name, "no_resident_model");
    req = request("rr-3", 1);
    req.model_id = "m".into();
    assert_eq!(adapter.generate(&req).unwrap_err().name, "model_not_resident");

    adapter.load_model("m").unwrap();
    assert!(adapter.generate(&request("rr-4", 1)).is_ok());
    // Backend saw both loads with the artifact path.
    assert_eq!(adapter.backend().loaded().len(), 2);
}

#[test]
fn unload_flow() {
    let adapter = mock_adapter(vec![65]);
    assert!(adapter.unload_model("m").unwrap());
    assert_eq!(adapter.backend().unloaded(), vec!["m".to_string()]);
    assert_eq!(adapter.generate(&request("u1", 1)).unwrap_err().name, "no_resident_model");
    assert!(!adapter.unload_model("m").unwrap()); // already unloaded
    assert_eq!(adapter.unload_model("ghost").unwrap_err().name, "unknown_model");
    assert_eq!(adapter.load_model("ghost").unwrap_err().name, "unknown_model");
}

// ---- Defect 5: request-id lifecycle ----

#[test]
fn request_id_lifecycle() {
    let adapter = mock_adapter(vec![65, 66]);
    // Unknown cancel: false, and it does not create/consume the id.
    assert!(!adapter.cancel_request("never-seen"));
    assert_eq!(adapter.request_status("never-seen"), RequestState::OutcomeUnknown);
    let response = adapter.generate(&request("never-seen", 4)).unwrap();
    assert_eq!(response.finish_reason, "stop");
    // Duplicate after completion: refused, state untouched, not rerun.
    let calls = adapter.backend().generate_calls();
    assert_eq!(
        adapter.generate(&request("never-seen", 2)).unwrap_err().name,
        "duplicate_request_id"
    );
    assert_eq!(adapter.request_status("never-seen"), RequestState::Completed);
    assert_eq!(adapter.backend().generate_calls(), calls);

    // Duplicate after failed validation: id was consumed by the failure.
    let mut bad = request("bad-sampling", 2);
    bad.sampling.temperature = f32::NAN;
    assert_eq!(adapter.generate(&bad).unwrap_err().name, "invalid_sampling");
    assert_eq!(adapter.request_status("bad-sampling"), RequestState::Failed);
    assert_eq!(
        adapter.generate(&request("bad-sampling", 2)).unwrap_err().name,
        "duplicate_request_id"
    );

    // Duplicate after cancellation (deadline already passed).
    let mut past = request("past-deadline", 2);
    past.deadline_unix_ms = 1;
    assert_eq!(adapter.generate(&past).unwrap().finish_reason, "cancelled");
    assert_eq!(
        adapter.generate(&request("past-deadline", 2)).unwrap_err().name,
        "duplicate_request_id"
    );
    assert!(!adapter.cancel_request("past-deadline"));
}

#[test]
fn duplicate_request_id_while_in_flight() {
    let data = b"x";
    let path = artifact("dup-inflight", data);
    let adapter = Arc::new(Adapter::new(
        MockBackend::new(vec![65; 100]).with_delay(Duration::from_millis(20)),
    ));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let worker_adapter = adapter.clone();
    let worker = std::thread::spawn(move || worker_adapter.generate(&request("dup-1", 100)));
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(
        adapter.generate(&request("dup-1", 100)).unwrap_err().name,
        "duplicate_request_id"
    );
    assert!(adapter.cancel_handle().cancel("dup-1"));
    assert_eq!(worker.join().unwrap().unwrap().finish_reason, "cancelled");
}

// ---- Defect 6: streaming SHA-256 ----

#[test]
fn streaming_sha256_chunk_equivalence() {
    for len in [0usize, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 1000, 65535, 65536, 65537] {
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let expected = sha256(&data);
        for chunk in [1usize, 3, 64, 65, 8192] {
            let mut hasher = Sha256::new();
            for piece in data.chunks(chunk) {
                hasher.update(piece);
            }
            assert_eq!(hasher.finalize(), expected, "len {len} chunk {chunk}");
        }
    }
}

#[test]
fn register_large_artifact_streaming() {
    let data: Vec<u8> = (0..8 * 1024 * 1024).map(|i| (i % 251) as u8).collect();
    let path = artifact("large", &data);
    let (digest, size) = hash_file(&path).unwrap();
    assert_eq!(size, data.len() as u64);
    assert_eq!(digest, sha256(&data));

    let mut id = identity(&data);
    // Fingerprint computed incrementally with odd chunk sizes.
    let mut hasher = Sha256::new();
    for piece in data.chunks(99_991) {
        hasher.update(piece);
    }
    id.weight_fingerprint = hasher.finalize();
    let adapter = Adapter::new(MockBackend::new(vec![65]));
    let outcome = adapter.register_model("big", id, &path, data.len() as u64);
    assert!(outcome.admitted, "{outcome:?}");
    adapter.load_model("big").unwrap();
    assert!(adapter.generate(&request("big-1", 1)).is_ok());
}

// ---- Defect 7: strict identity validation ----

#[test]
fn identity_validation() {
    let data = b"x";
    let path = artifact("identity", data);
    let adapter = Adapter::new(MockBackend::new(vec![]));
    let cases: Vec<IdentityCase> = vec![
        (Box::new(|i| i.architecture = "llama".into()), "invalid_architecture"),
        (Box::new(|i| i.architecture = String::new()), "invalid_architecture"),
        (Box::new(|i| i.model_version = String::new()), "invalid_model_version"),
        (Box::new(|i| i.weight_fingerprint = [0u8; 32]), "invalid_weight_fingerprint"),
        (Box::new(|i| i.tokenizer_identity = "bpe".into()), "invalid_tokenizer_identity"),
        (Box::new(|i| i.precision = "fp16".into()), "invalid_precision"),
        (Box::new(|i| i.max_context_tokens = 0), "invalid_max_context_tokens"),
        (
            Box::new(|i| i.max_context_tokens = 16_777_217),
            "invalid_max_context_tokens",
        ),
    ];
    for (mutate, expected) in cases {
        let mut id = identity(data);
        mutate(&mut id);
        let outcome = adapter.register_model("m", id, &path, 0);
        assert!(!outcome.admitted, "expected refusal {expected}");
        assert_eq!(outcome.refusal_reason, expected);
    }
    // Boundary values admitted.
    let mut id = identity(data);
    id.max_context_tokens = 16_777_216;
    assert!(adapter.register_model("m", id, &path, 0).admitted);
}

#[test]
fn model_id_validation() {
    let data = b"x";
    let path = artifact("model-id", data);
    let adapter = Adapter::new(MockBackend::new(vec![]));
    for bad in ["", ".", "..", "-x", ".x", "a..b", "Abc", "a/b", "a b", "a."] {
        let outcome = adapter.register_model(bad, identity(data), &path, 0);
        assert!(!outcome.admitted, "model_id {bad:?} admitted");
        assert_eq!(outcome.refusal_reason, "invalid_model_id", "model_id {bad:?}");
    }
    let too_long = "a".repeat(129);
    assert_eq!(
        adapter.register_model(&too_long, identity(data), &path, 0).refusal_reason,
        "invalid_model_id"
    );
    for good in ["m", "mt-anie-byte", "a.b-c_d1", "0abc"] {
        assert!(
            adapter.register_model(good, identity(data), &path, 0).admitted,
            "model_id {good:?} refused"
        );
    }
    assert!(adapter
        .register_model(&"a".repeat(128), identity(data), &path, 0)
        .admitted);
}

// ---- Defect 8: sampling / request validation ----

#[test]
fn sampling_and_request_validation() {
    let adapter = mock_adapter(vec![65, 66]);
    let cases: Vec<RequestCase> = vec![
        (Box::new(|r| r.sampling.temperature = f32::NAN), "invalid_sampling"),
        (Box::new(|r| r.sampling.temperature = f32::INFINITY), "invalid_sampling"),
        (Box::new(|r| r.sampling.temperature = -0.5), "invalid_sampling"),
        (Box::new(|r| r.sampling.temperature = 10.5), "invalid_sampling"),
        (Box::new(|r| r.sampling.top_p = f32::NAN), "invalid_sampling"),
        (Box::new(|r| r.sampling.top_p = -0.1), "invalid_sampling"),
        (Box::new(|r| r.sampling.top_p = 1.01), "invalid_sampling"),
        (Box::new(|r| r.sampling.top_k = 260), "invalid_sampling"),
        (Box::new(|r| r.max_new_tokens = 0), "invalid_max_new_tokens"),
        (Box::new(|r| r.stop_token_ids = vec![259]), "token_out_of_vocab"),
        (Box::new(|r| r.security_scope = "s".repeat(257)), "invalid_security_scope"),
        (Box::new(|r| r.deadline_unix_ms = -1), "invalid_deadline"),
    ];
    for (i, (mutate, expected)) in cases.into_iter().enumerate() {
        let id = format!("val-{i}");
        let mut req = request(&id, 2);
        mutate(&mut req);
        let err = adapter.generate(&req).unwrap_err();
        assert_eq!(err.name, expected, "case {i}");
        assert_eq!(adapter.request_status(&id), RequestState::Failed, "case {i}");
    }
    // None of the invalid requests reached the backend.
    assert_eq!(adapter.backend().generate_calls(), 0);

    // Boundary values are accepted.
    let mut req = request("val-ok", 2);
    req.sampling.temperature = 10.0;
    req.sampling.top_p = 1.0;
    req.sampling.top_k = 259;
    req.security_scope = "s".repeat(256);
    assert!(adapter.generate(&req).is_ok());

    // Invalid request ids are refused without consuming state.
    for bad_id in ["", "a\nb"] {
        assert_eq!(
            adapter.generate(&request(bad_id, 1)).unwrap_err().name,
            "invalid_request_id"
        );
    }
    assert_eq!(
        adapter.generate(&request(&"x".repeat(129), 1)).unwrap_err().name,
        "invalid_request_id"
    );
}

#[test]
fn deadline_in_past_is_cancelled_response() {
    let adapter = mock_adapter(vec![65, 66]);
    let mut req = request("past-1", 2);
    req.deadline_unix_ms = 1; // 1970: already passed
    let mut events = Vec::new();
    let response = adapter.generate_stream(&req, &mut |e| events.push(e)).unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    assert!(response.token_ids.is_empty());
    assert_eq!(adapter.request_status("past-1"), RequestState::Cancelled);
    assert_eq!(events.len(), 1);
    assert!(events[0].finished);
    assert_eq!(events[0].finish_reason, "cancelled");
    assert_eq!(adapter.backend().generate_calls(), 0);
}

// ---- Defect 9: hardware profile / resource status ----

#[test]
fn hardware_and_resource_status() {
    let data = b"0123456789";
    let path = artifact("hw", data);
    let adapter = Adapter::new(MockBackend::new(vec![65]));
    adapter.register_model("m", identity(data), &path, 0);

    let profile = adapter.get_hardware_profile();
    assert_eq!(profile.architecture, std::env::consts::ARCH);
    assert!(profile.logical_cores >= 1);
    assert!(!profile.cpu_tier.is_empty());
    #[cfg(target_os = "linux")]
    {
        assert!(profile.total_ram_bytes > 0);
        assert!(profile.available_ram_bytes > 0);
        assert!(profile.available_ram_bytes <= profile.total_ram_bytes);
    }

    let before = adapter.get_resource_status();
    assert_eq!(before.reserved_bytes, 0);
    assert_eq!(before.committed_bytes, 0);
    assert_eq!(before.reclaimable_bytes, 0);

    adapter.load_model("m").unwrap();
    let after = adapter.get_resource_status();
    assert_eq!(after.reserved_bytes, data.len() as u64);
    assert_eq!(after.committed_bytes, data.len() as u64);
    assert_eq!(
        after.headroom_bytes,
        after.available_bytes.saturating_sub(after.reserved_bytes)
    );
    #[cfg(target_os = "linux")]
    {
        assert!(after.capacity_bytes > 0);
        assert!(after.available_bytes <= after.capacity_bytes);
    }
}

// ---- Strict JSON (supports defects 3 and 10) ----

#[test]
fn json_strictness() {
    // Duplicate keys, trailing content, leading zeros, non-finite,
    // lone surrogates, unescaped controls: all rejected.
    for bad in [
        "{\"a\":1,\"a\":2}",
        "{\"a\":1} extra",
        "01",
        "1e999",
        "\"\\ud800\"",
        "\"\\udc00\"",
        "\"a\tb\"",
        "{'a':1}",
        "[1,]",
        "{\"a\":}",
        "tru",
        "+1",
        ".5",
        "NaN",
    ] {
        assert!(json::parse(bad).is_err(), "accepted {bad:?}");
    }
    // Exact integer precision beyond f64/i64.
    let value = json::parse("{\"seed\":18446744073709551615}").unwrap();
    assert_eq!(value.get("seed").unwrap().as_u64(), Some(u64::MAX));
    assert_eq!(json::serialize(&value), "{\"seed\":18446744073709551615}");
    // Surrogate pair + escapes round-trip.
    let value = json::parse("\"\\ud83d\\ude00\\n\\\"\"").unwrap();
    assert_eq!(value.as_str(), Some("😀\n\""));
    let round_trip = json::parse(&json::serialize(&value)).unwrap();
    assert_eq!(round_trip, value);
    // Nested structure round-trip; finished:false stays false.
    let value = json::parse("{\"finished\":false,\"token_id\":65,\"x\":[1,2.5,null,true]}").unwrap();
    assert_eq!(value.get("finished").unwrap().as_bool(), Some(false));
    assert_eq!(json::parse(&json::serialize(&value)).unwrap(), value);
    assert_eq!(Value::Float(1.0).to_string(), "1.0");
}

// ---- Review-2 defects (2026-12-31): deadline/cancel/frame isolation
// under ordinary adverse child behavior ----

#[test]
fn deaf_child_cannot_block_generate_or_cancel() {
    // Critical: child acks load, then stops reading stdin. A generate
    // line larger than the pipe buffer must not wedge generate past
    // its deadline, and cancel must return immediately (it previously
    // blocked on the stdin mutex behind the blocked write, freezing
    // the whole server).
    let data = b"x";
    let path = artifact("deaf", data);
    let mut id = identity(data);
    id.max_context_tokens = 1_000_000;
    let adapter = Arc::new(Adapter::new(process_backend("deaf", None)));
    adapter.register_model("m", id, &path, 0);
    adapter.load_model("m").unwrap();
    let mut req = request("deaf-1", 4);
    req.prompt_token_ids = vec![65; 200_000]; // ~800 KB line, pipe is 64 KB
    req.deadline_unix_ms = now_ms() + 500;
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = adapter.clone();
    std::thread::spawn(move || {
        let _ = tx.send(worker.generate(&req).map(|r| r.finish_reason));
    });
    std::thread::sleep(Duration::from_millis(300));
    let started = Instant::now();
    assert!(adapter.cancel_handle().cancel("deaf-1"));
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "cancel blocked behind deaf child: {:?}",
        started.elapsed()
    );
    let generate = rx
        .recv_timeout(Duration::from_secs(3))
        .expect("generate hung behind deaf child");
    assert_eq!(generate.unwrap(), "cancelled");
    assert_eq!(adapter.request_status("deaf-1"), RequestState::Cancelled);
}

#[test]
fn queued_request_deadline_and_cancel_return_promptly() {
    // A request queued behind a running generation honors its
    // deadline/cancellation while queued, returns promptly, and never
    // reaches the backend.
    let data = b"x";
    let path = artifact("queued", data);
    let adapter = Arc::new(Adapter::new(
        MockBackend::new(vec![65; 100]).with_delay(Duration::from_millis(30)),
    ));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let worker = adapter.clone();
    let first = std::thread::spawn(move || worker.generate(&request("q-first", 100)));
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(adapter.request_status("q-first"), RequestState::Decode);

    let mut second = request("q-second", 10);
    second.deadline_unix_ms = now_ms() + 300;
    let started = Instant::now();
    let response = adapter.generate(&second).unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "queued deadline returned late: {:?}",
        started.elapsed()
    );
    assert_eq!(adapter.request_status("q-second"), RequestState::Cancelled);

    let (tx, rx) = std::sync::mpsc::channel();
    let worker = adapter.clone();
    std::thread::spawn(move || {
        let _ = tx.send(worker.generate(&request("q-third", 10)).map(|r| r.finish_reason));
    });
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(adapter.request_status("q-third"), RequestState::Queued);
    assert!(adapter.cancel_handle().cancel("q-third"));
    let third = rx
        .recv_timeout(Duration::from_millis(1500))
        .expect("queued cancel returned late");
    assert_eq!(third.unwrap(), "cancelled");
    assert_eq!(adapter.request_status("q-third"), RequestState::Cancelled);

    // Only the first request ever reached the backend.
    assert_eq!(adapter.backend().generate_calls(), 1);
    assert!(adapter.cancel_handle().cancel("q-first"));
    assert_eq!(first.join().unwrap().unwrap().finish_reason, "cancelled");
}

#[test]
fn reserve_request_makes_immediate_cancel_win() {
    // Registration-before-spawn: reserve, cancel, then generate. The
    // cancel is accepted and the request never executes.
    let adapter = mock_adapter(vec![65, 66]);
    adapter.reserve_request("res-1").unwrap();
    assert_eq!(
        adapter.reserve_request("res-1").unwrap_err().name,
        "duplicate_request_id"
    );
    assert!(adapter.cancel_request("res-1"));
    let response = adapter.generate(&request("res-1", 4)).unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    assert!(response.token_ids.is_empty());
    assert_eq!(adapter.backend().generate_calls(), 0);
    assert_eq!(adapter.request_status("res-1"), RequestState::Cancelled);
    // Invalid ids are refused without consuming state.
    assert_eq!(
        adapter.reserve_request("").unwrap_err().name,
        "invalid_request_id"
    );
}

#[test]
fn stale_duplicate_ack_cannot_succeed_refused_load() {
    // Child sends a stale ack (earlier op_id) claiming success, then
    // the real ack refusing this load. The load must fail.
    let data = b"x";
    let path = artifact("dup-ack", data);
    let adapter = Adapter::new(process_backend("dup_ack", None));
    adapter.register_model("m", identity(data), &path, 0);
    let err = adapter.load_model("m").unwrap_err();
    assert_eq!(err.name, "backend_load_failed");
    assert_eq!(err.detail, "refused");
    assert_eq!(
        adapter.generate(&request("da-1", 1)).unwrap_err().name,
        "no_resident_model"
    );
}

#[test]
fn child_output_is_bounded_while_idle() {
    // Child spews 500k lines while the adapter is idle. With a bounded
    // stdout queue the child blocks writing (its completion marker
    // never appears) instead of the adapter buffering it all.
    let dir = temp_dir("spew");
    let state = dir.join("done");
    let data = b"x";
    let path = dir.join("model.gguf");
    std::fs::write(&path, data).unwrap();
    let adapter = Adapter::new(process_backend("spew", Some(&state)));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    std::thread::sleep(Duration::from_millis(1500));
    assert!(
        !state.exists(),
        "child finished spewing while idle: output buffered unboundedly"
    );
    drop(adapter); // kills the process group; spewing child dies
}

#[test]
fn grandchild_is_killed_on_recycle() {
    // Recycle kills the whole process group, not just the direct
    // child: a grandchild holding the pipes must not survive.
    let dir = temp_dir("grandchild");
    let state = dir.join("pid");
    let data = b"x";
    let path = dir.join("model.gguf");
    std::fs::write(&path, data).unwrap();
    let adapter = Adapter::new(process_backend("grandchild", Some(&state)));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let mut req = request("gc-1", 4);
    req.deadline_unix_ms = now_ms() + 600;
    let response = adapter.generate(&req).unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    let pid: i32 = std::fs::read_to_string(&state).unwrap().trim().parse().unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while std::path::Path::new(&format!("/proc/{pid}")).exists() {
        assert!(
            Instant::now() < deadline,
            "grandchild {pid} survived recycle"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn reload_after_recycle_respects_deadline() {
    // Auto-reload after a recycle (3 s ack) must honor the request
    // deadline (300 ms) instead of waiting out the load.
    let dir = temp_dir("reload-deadline");
    let state = dir.join("state");
    let data = b"x";
    let path = dir.join("model.gguf");
    std::fs::write(&path, data).unwrap();
    let adapter = Adapter::new(process_backend("reload_slow", Some(&state)));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    assert_eq!(
        adapter.generate(&request("bad-1", 2)).unwrap_err().name,
        "backend_protocol_violation"
    );
    let mut req = request("good-1", 4);
    req.deadline_unix_ms = now_ms() + 300;
    let started = Instant::now();
    let response = adapter.generate(&req).unwrap();
    assert_eq!(response.finish_reason, "cancelled");
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "auto-reload ignored deadline: {:?}",
        started.elapsed()
    );
}

#[test]
fn cancel_recycles_child_fresh_pid() {
    // Mutation guard: deleting the recycle on cancel must fail here.
    // The child records its pid on every load; after a cancelled slow
    // generate, the next generate must run on a NEW child pid and
    // complete promptly (not wait out the old child's 30 s sleep).
    let dir = temp_dir("recycle-pid");
    let state = dir.join("pids");
    let data = b"x";
    let path = dir.join("model.gguf");
    std::fs::write(&path, data).unwrap();
    let adapter = Arc::new(Adapter::new(process_backend("slow_pid", Some(&state))));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let worker = adapter.clone();
    let handle = std::thread::spawn(move || worker.generate(&request("pid-1", 10)));
    std::thread::sleep(Duration::from_millis(400));
    assert!(adapter.cancel_handle().cancel("pid-1"));
    assert_eq!(handle.join().unwrap().unwrap().finish_reason, "cancelled");

    let started = Instant::now();
    let response = adapter.generate(&request("pid-2", 4)).unwrap();
    assert_eq!(response.token_ids, vec![65, 66]);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "next generate waited on old child: {:?}",
        started.elapsed()
    );
    let pids_text = std::fs::read_to_string(&state).unwrap();
    let pids: Vec<&str> = pids_text.split_whitespace().collect();
    assert_eq!(pids.len(), 2, "expected two child generations, pids={pids:?}");
    assert_ne!(pids[0], pids[1], "cancel did not recycle the child");
}

#[path = "regression/generation.rs"]
mod generation;

#[path = "regression/process.rs"]
mod process;
#[path = "regression/bounds.rs"]
mod bounds;

use mt_anie_model_adapter::sha256::{hex, sha256};
use mt_anie_model_adapter::*;
use std::path::PathBuf;

fn artifact(tag: &str, data: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mt-anie-adapter-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.gguf");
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

#[test]
fn sha256_known_vectors() {
    assert_eq!(
        hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn register_pin_and_lifecycle_and_golden_stream() {
    let data = b"fake gguf bytes";
    let path = artifact("golden", data);
    // Golden ids from the qualified package's SmolLM2 run, via mock backend.
    let golden = vec![7042 % 259, 30, 7042 % 259, 314 % 259, 260 % 259, 3995 % 259, 2240 % 259, 281 % 259];
    let adapter = Adapter::new(MockBackend::new(golden.clone()));

    let bad = adapter.register_model("mt-anie-byte", identity(b"other"), &path, 0);
    assert!(!bad.admitted);
    assert_eq!(bad.refusal_reason, "artifact_hash_mismatch");

    let ok = adapter.register_model("mt-anie-byte", identity(data), &path, data.len() as u64);
    assert!(ok.admitted, "{ok:?}");
    assert!(adapter.generate(&request("r0", 8)).is_err()); // not resident yet
    assert!(adapter.load_model("mt-anie-byte").unwrap());
    // The backend actually received the verified artifact path.
    let loaded = adapter.backend().loaded();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].0, "mt-anie-byte");
    assert_eq!(loaded[0].1, std::fs::canonicalize(&path).unwrap());
    assert!(adapter.health().healthy);
    assert_eq!(adapter.describe_capabilities().contract_version, "mt-anie.v1");

    let mut events = Vec::new();
    let response = adapter
        .generate_stream(&request("r1", 16), &mut |e| events.push(e))
        .unwrap();
    assert_eq!(response.token_ids, golden);
    assert_eq!(response.finish_reason, "stop");
    assert_eq!(events.len(), 9); // 8 tokens + finished
    assert!(events.last().unwrap().finished);
    assert_eq!(adapter.request_status("r1"), RequestState::Completed);
    assert!(!adapter.cancel_request("r1")); // already completed
}

#[test]
fn stop_length_cancel_and_refusals() {
    let data = b"x";
    let path = artifact("limits", data);
    let adapter = Adapter::new(MockBackend::new(vec![1, 2, 3, 4, 5]));
    assert!(adapter.register_model("m", identity(data), &path, 0).admitted);
    adapter.load_model("m").unwrap();

    let mut req = request("stop", 10);
    req.stop_token_ids = vec![3];
    let r = adapter.generate(&req).unwrap();
    assert_eq!(r.token_ids, vec![1, 2, 3]);
    assert_eq!(r.finish_reason, "stop");

    let r = adapter.generate(&request("len", 2)).unwrap();
    assert_eq!(r.token_ids, vec![1, 2]);
    assert_eq!(r.finish_reason, "length");

    // Unknown / not-yet-submitted ids cannot be cancelled (no
    // pre-cancellation); the id stays usable for a real submission.
    assert!(!adapter.cancel_request("pre-cancelled"));
    assert_eq!(adapter.request_status("pre-cancelled"), RequestState::OutcomeUnknown);
    let r = adapter.generate(&request("pre-cancelled", 5)).unwrap();
    assert_eq!(r.token_ids, vec![1, 2, 3, 4, 5]);
    assert_eq!(adapter.request_status("pre-cancelled"), RequestState::Completed);
    // Duplicate submission of a terminal id is refused, never rerun.
    assert_eq!(
        adapter.generate(&request("pre-cancelled", 5)).unwrap_err().name,
        "duplicate_request_id"
    );

    let mut req = request("overflow", 40000);
    req.prompt_token_ids = vec![1; 100];
    assert_eq!(adapter.generate(&req).unwrap_err().name, "context_overflow");

    let mut req = request("vocab", 1);
    req.prompt_token_ids = vec![259];
    assert_eq!(adapter.generate(&req).unwrap_err().name, "token_out_of_vocab");
    assert_eq!(adapter.request_status("never-seen"), RequestState::OutcomeUnknown);
}

#[test]
fn byte_tokenizer_roundtrip_arabic() {
    let data = b"x";
    let path = artifact("tok", data);
    let adapter = Adapter::new(MockBackend::new(vec![]));
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let text = "مدة الاحتفاظ 42";
    let (ids, model) = adapter.tokenize("", text).unwrap();
    assert_eq!(model, "m");
    assert_eq!(ids.len(), text.len()); // bytes, no BOS/EOS inserted
    assert!(ids.iter().all(|t| *t < 256));
    let (back, _) = adapter.detokenize("", &ids).unwrap();
    assert_eq!(back, text);
    assert_eq!(adapter.detokenize("", &[259]).unwrap_err().name, "token_out_of_vocab");
}

#[test]
fn process_backend_json_lines() {
    // A tiny shell shim stands in for the model-side process; this
    // proves the sidecar boundary, not a real engine link.
    let script = r#"
import sys, json, os
for line in sys.stdin:
    o = json.loads(line)
    if "load_model" in o:
        ok = os.path.exists(o.get("artifact_path", ""))
        print(json.dumps({"loaded": ok, "model_id": o["load_model"], "op_id": o.get("op_id")}), flush=True)
    elif "unload_model" in o:
        print(json.dumps({"unloaded": True, "model_id": o["unload_model"], "op_id": o.get("op_id")}), flush=True)
    elif "cancel" in o:
        pass
    elif "request_id" in o:
        rid = o["request_id"]
        print(json.dumps({"request_id": rid, "token_id": 65}), flush=True)
        print(json.dumps({"request_id": rid, "token_id": 66}), flush=True)
        print(json.dumps({"request_id": rid, "finished": True, "finish_reason": "stop"}), flush=True)
"#;
    let backend = ProcessBackend::spawn("python3", &["-c", script]).unwrap();
    let data = b"x";
    let path = artifact("proc", data);
    let adapter = Adapter::new(backend);
    adapter.register_model("m", identity(data), &path, 0);
    adapter.load_model("m").unwrap();
    let r = adapter.generate(&request("p1", 4)).unwrap();
    assert_eq!(r.token_ids, vec![65, 66]);
    assert_eq!(r.finish_reason, "stop");
    assert!(adapter.health().healthy);
}

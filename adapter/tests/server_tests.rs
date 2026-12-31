//! Defect 10 regression tests: the `mt-anie-adapter` JSON-lines server
//! binary dispatching all 13 mt-anie.v1 RPCs, with concurrent cancel
//! during generate_stream.

use mt_anie_model_adapter::json::{self, Value};
use mt_anie_model_adapter::sha256::{hex, sha256};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Duration;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn artifact(data: &[u8]) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "mt-anie-adapter-server-{}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.gguf");
    std::fs::write(&path, data).unwrap();
    path
}

struct Server {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<String>,
}

impl Server {
    fn spawn(args: &[&str]) -> Server {
        let mut child = Command::new(env!("CARGO_BIN_EXE_mt-anie-adapter"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(line) => {
                        if tx.send(line).is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                }
            }
        });
        Server { child, stdin, rx }
    }

    fn send_raw(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn send(&mut self, id: Value, method: &str, params: Value) {
        let request = json::obj(vec![
            ("id", id),
            ("method", Value::String(method.to_string())),
            ("params", params),
        ]);
        self.send_raw(&json::serialize(&request));
    }

    fn recv(&self) -> Value {
        let line = self
            .rx
            .recv_timeout(Duration::from_secs(10))
            .expect("timed out waiting for server response");
        json::parse(&line).unwrap_or_else(|e| panic!("server sent invalid JSON {line:?}: {e}"))
    }

    /// Send a call and read until its result/error line, collecting any
    /// event lines for the same id along the way.
    fn call(&mut self, id: &str, method: &str, params: Value) -> (Value, Vec<Value>) {
        self.send(Value::String(id.to_string()), method, params);
        let mut events = Vec::new();
        loop {
            let message = self.recv();
            assert_eq!(
                message.get("id").and_then(Value::as_str),
                Some(id),
                "unexpected message {message}"
            );
            if let Some(event) = message.get("event") {
                events.push(event.clone());
                continue;
            }
            return (message, events);
        }
    }

    fn call_ok(&mut self, id: &str, method: &str, params: Value) -> Value {
        let (message, _) = self.call(id, method, params);
        message
            .get("result")
            .cloned()
            .unwrap_or_else(|| panic!("{method} failed: {message}"))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn register_params(path: &Path, data: &[u8]) -> Value {
    json::obj(vec![
        ("model_id", Value::String("m".into())),
        (
            "artifact_path",
            Value::String(path.to_string_lossy().into_owned()),
        ),
        ("artifact_size_bytes", Value::UInt(data.len() as u64)),
        (
            "identity",
            json::obj(vec![
                ("architecture", Value::String("mt-anie-byte".into())),
                ("model_version", Value::String("test".into())),
                (
                    "weight_fingerprint_hex",
                    Value::String(hex(&sha256(data))),
                ),
                ("tokenizer_identity", Value::String("byte-259".into())),
                ("precision", Value::String("gguf".into())),
                ("max_context_tokens", Value::UInt(32768)),
            ]),
        ),
    ])
}

fn generate_params(request_id: &str, max_new: u64) -> Value {
    json::obj(vec![
        ("request_id", Value::String(request_id.to_string())),
        ("model_id", Value::String(String::new())),
        (
            "prompt_token_ids",
            Value::Array(vec![Value::UInt(72), Value::UInt(105)]),
        ),
        ("max_new_tokens", Value::UInt(max_new)),
    ])
}

#[test]
fn server_all_rpcs_mock_backend() {
    let data = b"fake gguf";
    let path = artifact(data);
    let mut server = Server::spawn(&["--backend", "mock", "--mock-tokens", "65,66,67"]);

    // Invalid JSON: typed error, server keeps serving.
    server.send_raw("this is not json");
    let message = server.recv();
    assert_eq!(
        message.get("error").and_then(|e| e.get("name")).and_then(Value::as_str),
        Some("invalid_json")
    );

    // Unknown method.
    let (message, _) = server.call("u1", "explode", json::obj(vec![]));
    assert_eq!(
        message.get("error").and_then(|e| e.get("name")).and_then(Value::as_str),
        Some("unknown_method")
    );

    let caps = server.call_ok("c1", "describe_capabilities", json::obj(vec![]));
    assert_eq!(caps.get("contract_version").and_then(Value::as_str), Some("mt-anie.v1"));

    let hardware = server.call_ok("h1", "get_hardware_profile", json::obj(vec![]));
    assert_eq!(
        hardware.get("architecture").and_then(Value::as_str),
        Some(std::env::consts::ARCH)
    );
    assert!(hardware.get("logical_cores").and_then(Value::as_u64).unwrap() >= 1);

    let resource = server.call_ok("r1", "get_resource_status", json::obj(vec![]));
    assert!(resource.get("capacity_bytes").is_some());
    assert_eq!(resource.get("reserved_bytes").and_then(Value::as_u64), Some(0));

    let registered = server.call_ok("reg1", "register_model", register_params(&path, data));
    assert_eq!(registered.get("admitted").and_then(Value::as_bool), Some(true));

    let loaded = server.call_ok(
        "l1",
        "load_model",
        json::obj(vec![("model_id", Value::String("m".into()))]),
    );
    assert_eq!(loaded.get("resident").and_then(Value::as_bool), Some(true));

    // Streaming: 3 token events + finished event, then the result line.
    let (message, events) = server.call("g1", "generate_stream", generate_params("s-1", 8));
    let result = message.get("result").unwrap();
    assert_eq!(result.get("finish_reason").and_then(Value::as_str), Some("stop"));
    let token_ids: Vec<u64> = result
        .get("token_ids")
        .and_then(Value::as_array)
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap())
        .collect();
    assert_eq!(token_ids, vec![65, 66, 67]);
    assert_eq!(events.len(), 4);
    assert_eq!(events[3].get("finished").and_then(Value::as_bool), Some(true));

    let generated = server.call_ok("g2", "generate", generate_params("s-2", 2));
    assert_eq!(generated.get("finish_reason").and_then(Value::as_str), Some("length"));

    // Duplicate request_id over the wire: typed refusal.
    let (message, _) = server.call("g3", "generate", generate_params("s-2", 2));
    assert_eq!(
        message.get("error").and_then(|e| e.get("name")).and_then(Value::as_str),
        Some("duplicate_request_id")
    );

    // Unknown cancel: false. Status of completed: completed.
    let cancelled = server.call_ok(
        "x1",
        "cancel_request",
        json::obj(vec![("request_id", Value::String("ghost".into()))]),
    );
    assert_eq!(
        cancelled.get("cancellation_accepted").and_then(Value::as_bool),
        Some(false)
    );
    let status = server.call_ok(
        "st1",
        "get_request_status",
        json::obj(vec![("request_id", Value::String("s-1".into()))]),
    );
    assert_eq!(status.get("state").and_then(Value::as_str), Some("completed"));

    let tokenized = server.call_ok(
        "t1",
        "tokenize",
        json::obj(vec![("text", Value::String("Hi".into()))]),
    );
    assert_eq!(tokenized.get("model_id").and_then(Value::as_str), Some("m"));
    let detokenized = server.call_ok(
        "t2",
        "detokenize",
        json::obj(vec![(
            "token_ids",
            Value::Array(vec![Value::UInt(72), Value::UInt(105)]),
        )]),
    );
    assert_eq!(detokenized.get("text").and_then(Value::as_str), Some("Hi"));

    let health = server.call_ok("hh1", "health", json::obj(vec![]));
    assert_eq!(health.get("healthy").and_then(Value::as_bool), Some(true));

    let unloaded = server.call_ok(
        "un1",
        "unload_model",
        json::obj(vec![("model_id", Value::String("m".into()))]),
    );
    assert_eq!(unloaded.get("unloaded").and_then(Value::as_bool), Some(true));
    let (message, _) = server.call("g4", "generate", generate_params("s-3", 2));
    assert_eq!(
        message.get("error").and_then(|e| e.get("name")).and_then(Value::as_str),
        Some("no_resident_model")
    );
}

#[test]
fn server_concurrent_cancel_during_generate_stream() {
    let data = b"x";
    let path = artifact(data);
    let tokens = vec!["65"; 50].join(",");
    let mut server = Server::spawn(&[
        "--backend",
        "mock",
        "--mock-tokens",
        &tokens,
        "--mock-delay-ms",
        "30",
    ]);
    server.call_ok("reg", "register_model", register_params(&path, data));
    server.call_ok(
        "load",
        "load_model",
        json::obj(vec![("model_id", Value::String("m".into()))]),
    );

    server.send(
        Value::String("g".into()),
        "generate_stream",
        generate_params("slow-1", 50),
    );
    // Wait for the first token event, proving generation is in flight.
    let message = server.recv();
    assert!(message.get("event").is_some(), "expected event, got {message}");
    // Cancel on the same connection while generate_stream is running.
    server.send(
        Value::String("c".into()),
        "cancel_request",
        json::obj(vec![("request_id", Value::String("slow-1".into()))]),
    );
    let mut cancel_accepted = None;
    let mut generate_result = None;
    while cancel_accepted.is_none() || generate_result.is_none() {
        let message = server.recv();
        match message.get("id").and_then(Value::as_str) {
            Some("c") => {
                cancel_accepted = message
                    .get("result")
                    .and_then(|r| r.get("cancellation_accepted"))
                    .and_then(Value::as_bool);
            }
            Some("g") => {
                if let Some(result) = message.get("result") {
                    generate_result = Some(result.clone());
                }
            }
            other => panic!("unexpected message id {other:?}: {message}"),
        }
    }
    assert_eq!(cancel_accepted, Some(true));
    let result = generate_result.unwrap();
    assert_eq!(result.get("finish_reason").and_then(Value::as_str), Some("cancelled"));
    let token_count = result
        .get("token_ids")
        .and_then(Value::as_array)
        .unwrap()
        .len();
    assert!(token_count < 50, "cancel did not stop generation: {token_count} tokens");

    let status = server.call_ok(
        "st",
        "get_request_status",
        json::obj(vec![("request_id", Value::String("slow-1".into()))]),
    );
    assert_eq!(status.get("state").and_then(Value::as_str), Some("cancelled"));
}

#[test]
fn server_process_backend() {
    let data = b"x";
    let path = artifact(data);
    let shim = r#"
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
        print(json.dumps({"request_id": rid, "finished": True, "finish_reason": "stop"}), flush=True)
"#;
    let mut server = Server::spawn(&["--backend", "process", "--", "python3", "-c", shim]);
    server.call_ok("reg", "register_model", register_params(&path, data));
    server.call_ok(
        "load",
        "load_model",
        json::obj(vec![("model_id", Value::String("m".into()))]),
    );
    let generated = server.call_ok("g", "generate", generate_params("p-1", 4));
    assert_eq!(generated.get("finish_reason").and_then(Value::as_str), Some("stop"));
    let health = server.call_ok("h", "health", json::obj(vec![]));
    assert_eq!(health.get("healthy").and_then(Value::as_bool), Some(true));
}

#[test]
fn server_cli() {
    let help = Command::new(env!("CARGO_BIN_EXE_mt-anie-adapter"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("mt-anie-adapter"));

    let bogus = Command::new(env!("CARGO_BIN_EXE_mt-anie-adapter"))
        .args(["--backend", "bogus"])
        .output()
        .unwrap();
    assert!(!bogus.status.success());

    let no_program = Command::new(env!("CARGO_BIN_EXE_mt-anie-adapter"))
        .args(["--backend", "process"])
        .output()
        .unwrap();
    assert!(!no_program.status.success());
}

#[test]
fn server_cancel_immediately_after_generate_always_accepted() {
    // Review-2 race: cancel sent on the very next line after generate
    // was refused 200/200 (registration had not happened yet on the
    // spawned thread) and the request then executed. The server now
    // reserves the request_id synchronously before spawning, so every
    // immediate cancel is accepted and the request ends cancelled.
    let data = b"x";
    let path = artifact(data);
    let tokens = vec!["65"; 50].join(",");
    for trial in 0..20 {
        let mut server = Server::spawn(&[
            "--backend",
            "mock",
            "--mock-tokens",
            &tokens,
            "--mock-delay-ms",
            "20",
        ]);
        server.call_ok("reg", "register_model", register_params(&path, data));
        server.call_ok(
            "load",
            "load_model",
            json::obj(vec![("model_id", Value::String("m".into()))]),
        );
        server.send(
            Value::String("g".into()),
            "generate",
            generate_params("imm-1", 50),
        );
        server.send(
            Value::String("c".into()),
            "cancel_request",
            json::obj(vec![("request_id", Value::String("imm-1".into()))]),
        );
        let mut cancel_accepted = None;
        let mut finish_reason = None;
        while cancel_accepted.is_none() || finish_reason.is_none() {
            let message = server.recv();
            match message.get("id").and_then(Value::as_str) {
                Some("c") => {
                    cancel_accepted = message
                        .get("result")
                        .and_then(|r| r.get("cancellation_accepted"))
                        .and_then(Value::as_bool);
                }
                Some("g") => {
                    if let Some(result) = message.get("result") {
                        finish_reason = result
                            .get("finish_reason")
                            .and_then(Value::as_str)
                            .map(|s| s.to_string());
                    }
                }
                other => panic!("trial {trial}: unexpected message id {other:?}: {message}"),
            }
        }
        assert_eq!(cancel_accepted, Some(true), "trial {trial}");
        assert_eq!(finish_reason.as_deref(), Some("cancelled"), "trial {trial}");
    }
}

#[test]
fn server_health_responds_during_slow_load() {
    // A slow load must not freeze line reading: health sent after the
    // load line is answered before the load completes.
    let data = b"x";
    let path = artifact(data);
    let shim = r#"
import sys, json, time
for line in sys.stdin:
    o = json.loads(line)
    if "load_model" in o:
        time.sleep(2)
        print(json.dumps({"loaded": True, "model_id": o["load_model"], "op_id": o.get("op_id")}), flush=True)
    elif "request_id" in o:
        print(json.dumps({"request_id": o["request_id"], "finished": True, "finish_reason": "stop"}), flush=True)
"#;
    let mut server = Server::spawn(&["--backend", "process", "--", "python3", "-c", shim]);
    server.call_ok("reg", "register_model", register_params(&path, data));
    server.send(
        Value::String("load".into()),
        "load_model",
        json::obj(vec![("model_id", Value::String("m".into()))]),
    );
    server.send(Value::String("h".into()), "health", json::obj(vec![]));
    // First response back must be health, not the 2s load.
    let message = server.recv();
    assert_eq!(
        message.get("id").and_then(Value::as_str),
        Some("h"),
        "health was stuck behind slow load: {message}"
    );
    let message = server.recv();
    assert_eq!(message.get("id").and_then(Value::as_str), Some("load"));
    assert_eq!(
        message
            .get("result")
            .and_then(|r| r.get("resident"))
            .and_then(Value::as_bool),
        Some(true)
    );
}

#[path = "server/admission.rs"]
mod admission;

//! mt-anie-adapter: mt-anie.v1 JSON-lines server over stdin/stdout.
//!
//! Usage:
//!   mt-anie-adapter [--backend mock] [--mock-tokens 65,66,67]
//!                [--mock-delay-ms N]
//!   mt-anie-adapter --backend process -- <program> [args...]
//!
//! `--backend mock` (default) uses the deterministic MockBackend;
//! `--backend process` spawns the given child program speaking the
//! ProcessBackend JSON-lines protocol documented in the library's
//! `backend` module.
//!
//! Wire protocol: one JSON object per line.
//!   Request:  {"id": <any JSON value, echoed back; optional>,
//!              "method": "<name>", "params": { ... }}
//!   Result:   {"id": ..., "result": { ... }}
//!   Error:    {"id": ..., "error": {"name": "<stable refusal name>",
//!              "detail": "..."}}
//!   Event (generate_stream only, before the final result/error line):
//!             {"id": ..., "event": {"request_id": "...", "token_id": N,
//!              "finished": false, "finish_reason": ""}}
//!
//! Methods (all 13 mt-anie.v1 RPCs; short aliases in parentheses):
//!   describe_capabilities, get_hardware_profile (hardware),
//!   get_resource_status (resource), register_model (register),
//!   load_model (load), unload_model (unload), generate, generate_stream,
//!   cancel_request (cancel), get_request_status (status), tokenize,
//!   detokenize, health.
//!
//! Params mirror the proto fields. register_model takes
//!   {"model_id": "...", "artifact_path": "...",
//!    "artifact_size_bytes": N (optional),
//!    "identity": {"architecture": "mt-anie-byte", "model_version": "...",
//!                 "weight_fingerprint_hex": "<64 hex>",
//!                 "tokenizer_identity": "byte-259", "precision": "gguf",
//!                 "max_context_tokens": N}}
//! (weight_fingerprint as an array of 32 byte values is also accepted.)
//! generate/generate_stream take
//!   {"request_id": "...", "model_id": "" (empty = resident),
//!    "prompt_token_ids": [..], "max_new_tokens": N,
//!    "sampling": {"temperature": f, "top_k": n, "top_p": f,
//!                 "seed": n, "greedy": bool},
//!    "stop_token_ids": [..], "deadline_unix_ms": N,
//!    "security_scope": "..."}
//! with proto defaults for omitted fields.
//!
//! Concurrency: bounded workers run data requests. The reader handles
//! cancel, status and health directly, even when workers are busy.
//! Responses may arrive out of order. Wait for a method's result before
//! sending a dependent call (e.g. load after register).
//!
//! For generate/generate_stream the main thread first parses the
//! request and synchronously reserves its request_id in the adapter
//! before spawning the worker, so a cancel_request sent immediately
//! after the generate line is always accepted (never refused because
//! registration had not happened yet while the request then ran).
//! On stdin EOF the server finishes in-flight requests, then exits.

use mt_anie_model_adapter::json::{self, Value};
use mt_anie_model_adapter::{
    Adapter, Backend, GenerateEvent, GenerateRequest, MockBackend, ModelIdentity,
    ProcessBackend, Refusal, SamplingParams,
};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024 * 1024;
const MAX_WORKERS: usize = 64;
const MAX_IN_FLIGHT_BYTES: usize = 4 * MAX_REQUEST_LINE_BYTES;

const USAGE: &str = "\
mt-anie-adapter — mt-anie.v1 JSON-lines server over stdin/stdout

USAGE:
  mt-anie-adapter [--backend mock] [--mock-tokens 65,66,67] [--mock-delay-ms N]
  mt-anie-adapter --backend process -- <program> [args...]
  mt-anie-adapter --help

Requests are one JSON object per line:
  {\"id\": <echoed>, \"method\": \"<name>\", \"params\": { ... }}
Responses are {\"id\": ..., \"result\": {...}} or
  {\"id\": ..., \"error\": {\"name\": \"...\", \"detail\": \"...\"}};
generate_stream first emits {\"id\": ..., \"event\": {...}} lines.

Methods: describe_capabilities, get_hardware_profile, get_resource_status,
register_model, load_model, unload_model, generate, generate_stream,
cancel_request, get_request_status, tokenize, detokenize, health.
";

enum AnyBackend {
    Mock(MockBackend),
    Process(ProcessBackend),
}

impl Backend for AnyBackend {
    fn generate(
        &self,
        request: &GenerateRequest,
        cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal> {
        match self {
            AnyBackend::Mock(b) => b.generate(request, cancelled, on_event),
            AnyBackend::Process(b) => b.generate(request, cancelled, on_event),
        }
    }

    fn cancel(&self, request_id: &str) {
        match self {
            AnyBackend::Mock(b) => b.cancel(request_id),
            AnyBackend::Process(b) => b.cancel(request_id),
        }
    }

    fn healthy(&self) -> bool {
        match self {
            AnyBackend::Mock(b) => b.healthy(),
            AnyBackend::Process(b) => b.healthy(),
        }
    }

    fn load(
        &self,
        model_id: &str,
        artifact_path: &Path,
        artifact_size: u64,
        fingerprint: &[u8; 32],
    ) -> Result<(), Refusal> {
        match self {
            AnyBackend::Mock(b) => b.load(model_id, artifact_path, artifact_size, fingerprint),
            AnyBackend::Process(b) => {
                b.load(model_id, artifact_path, artifact_size, fingerprint)
            }
        }
    }

    fn unload(&self, model_id: &str) -> Result<(), Refusal> {
        match self {
            AnyBackend::Mock(b) => b.unload(model_id),
            AnyBackend::Process(b) => b.unload(model_id),
        }
    }
}

type Writer = Arc<Mutex<BufWriter<std::io::Stdout>>>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn write_line(writer: &Writer, value: &Value) {
    let mut out = lock(writer);
    let _ = writeln!(out, "{}", json::serialize(value));
    let _ = out.flush();
}

struct RpcError {
    name: String,
    detail: String,
}

impl RpcError {
    fn new(name: &str, detail: String) -> Self {
        Self {
            name: name.to_string(),
            detail,
        }
    }
}

impl From<Refusal> for RpcError {
    fn from(r: Refusal) -> Self {
        Self {
            name: r.name,
            detail: r.detail,
        }
    }
}

fn invalid_params(detail: String) -> RpcError {
    RpcError::new("invalid_params", detail)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let backend = match parse_cli(&args) {
        Ok(backend) => backend,
        Err(CliOutcome::Help) => {
            print!("{USAGE}");
            return;
        }
        Err(CliOutcome::Error(message)) => {
            eprintln!("mt-anie-adapter: {message}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let adapter = Arc::new(Adapter::new(backend));
    let writer: Writer = Arc::new(Mutex::new(BufWriter::new(std::io::stdout())));
    serve(adapter, writer);
}

enum CliOutcome {
    Help,
    Error(String),
}

fn parse_cli(args: &[String]) -> Result<AnyBackend, CliOutcome> {
    let mut backend_kind = "mock".to_string();
    let mut mock_tokens: Vec<u32> = Vec::new();
    let mut mock_delay_ms: u64 = 0;
    let mut program: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => return Err(CliOutcome::Help),
            "--backend" => {
                i += 1;
                backend_kind = args
                    .get(i)
                    .cloned()
                    .ok_or_else(|| CliOutcome::Error("--backend needs a value".into()))?;
            }
            "--mock-tokens" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| CliOutcome::Error("--mock-tokens needs a value".into()))?;
                mock_tokens = parse_mock_tokens(value)?;
            }
            "--mock-delay-ms" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| CliOutcome::Error("--mock-delay-ms needs a value".into()))?;
                mock_delay_ms = value
                    .parse()
                    .map_err(|_| CliOutcome::Error(format!("invalid --mock-delay-ms {value:?}")))?;
            }
            "--" => {
                program = args[i + 1..].to_vec();
                break;
            }
            other => {
                return Err(CliOutcome::Error(format!("unknown argument {other:?}")));
            }
        }
        i += 1;
    }
    match backend_kind.as_str() {
        "mock" => {
            if !program.is_empty() {
                return Err(CliOutcome::Error(
                    "program arguments require --backend process".into(),
                ));
            }
            Ok(AnyBackend::Mock(
                MockBackend::new(mock_tokens)
                    .with_delay(Duration::from_millis(mock_delay_ms)),
            ))
        }
        "process" => {
            let (program_name, program_args) = program
                .split_first()
                .ok_or_else(|| {
                    CliOutcome::Error("--backend process needs `-- <program> [args...]`".into())
                })?;
            let arg_refs: Vec<&str> = program_args.iter().map(|a| a.as_str()).collect();
            ProcessBackend::spawn(program_name, &arg_refs)
                .map(AnyBackend::Process)
                .map_err(|e| CliOutcome::Error(format!("{}: {}", e.name, e.detail)))
        }
        other => Err(CliOutcome::Error(format!(
            "unknown --backend {other:?} (expected mock|process)"
        ))),
    }
}

fn parse_mock_tokens(value: &str) -> Result<Vec<u32>, CliOutcome> {
    if value.is_empty() {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .map(|part| {
            let token: u32 = part
                .trim()
                .parse()
                .map_err(|_| CliOutcome::Error(format!("invalid --mock-tokens entry {part:?}")))?;
            if token >= mt_anie_model_adapter::BYTE_VOCAB {
                return Err(CliOutcome::Error(format!(
                    "--mock-tokens entry {token} >= {}",
                    mt_anie_model_adapter::BYTE_VOCAB
                )));
            }
            Ok(token)
        })
        .collect()
}

fn serve(adapter: Arc<Adapter<AnyBackend>>, writer: Writer) {
    let stdin = std::io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut request_threads: Vec<(usize, std::thread::JoinHandle<()>)> = Vec::new();
    let mut deferred = None;
    loop {
        // Dropping the previous sender releases its worker after this
        // buffered frame, including on validation errors and continue.
        let _release_after_frame = deferred.take();
        let line = match read_request_line(&mut reader) {
            RequestLine::Line(line) => line,
            RequestLine::Eof => break,
            RequestLine::Oversized => {
                write_line(
                    &writer,
                    &error_response(
                        &Value::Null,
                        &RpcError::new(
                            "request_too_large",
                            format!("request line exceeds {MAX_REQUEST_LINE_BYTES} bytes"),
                        ),
                    ),
                );
                continue;
            }
            RequestLine::InvalidUtf8 => {
                let err = RpcError::new("invalid_json", "request line is not valid UTF-8".into());
                write_line(&writer, &error_response(&Value::Null, &err));
                continue;
            }
            RequestLine::Io(detail) => {
                eprintln!("mt-anie-adapter: stdin read error: {detail}");
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let request = match json::parse(&line) {
            Ok(value) => value,
            Err(e) => {
                write_line(
                    &writer,
                    &error_response(&Value::Null, &RpcError::new("invalid_json", e)),
                );
                continue;
            }
        };
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let method = match request.get("method").and_then(Value::as_str) {
            Some(method) => method.to_string(),
            None => {
                write_line(
                    &writer,
                    &error_response(
                        &id,
                        &invalid_params("request needs a string \"method\"".into()),
                    ),
                );
                continue;
            }
        };
        let mut params = match request.get("params") {
            None => Value::Object(Vec::new()),
            Some(p @ Value::Object(_)) => p.clone(),
            Some(_) => {
                write_line(
                    &writer,
                    &error_response(&id, &invalid_params("\"params\" must be an object".into())),
                );
                continue;
            }
        };
        if matches!(method.as_str(), "cancel" | "cancel_request" | "status" | "get_request_status" | "health") {
            dispatch(&adapter, &writer, &id, &method, &params, None);
            continue;
        }
        request_threads.retain(|(_, handle)| !handle.is_finished());
        let bytes = line.len();
        let in_flight: usize = request_threads.iter().map(|(n, _)| n).sum();
        if request_threads.len() >= MAX_WORKERS || in_flight + bytes > MAX_IN_FLIGHT_BYTES {
            let error = RpcError::new("server_busy", "request queue is full".into());
            write_line(&writer, &error_response(&id, &error));
            continue;
        }
        // For generate methods, parse + reserve the request_id HERE, on
        // the reading thread, before spawning: an immediate cancel on
        // the next line then always finds the request registered.
        let mut prepared_generate: Option<GenerateRequest> = None;
        if method == "generate" || method == "generate_stream" {
            match parse_generate_request(&params) {
                Ok(request) => match adapter.reserve_request(&request.request_id) {
                    Ok(()) => prepared_generate = Some(request),
                    Err(e) => {
                        write_line(&writer, &error_response(&id, &RpcError::from(e)));
                        continue;
                    }
                },
                Err(e) => {
                    write_line(&writer, &error_response(&id, &e));
                    continue;
                }
            }
        }
        // Queued generations need only the typed request, not its JSON tree.
        if prepared_generate.is_some() {
            params = Value::Null;
        }
        let adapter = adapter.clone();
        let writer = writer.clone();
        // Give a cancel already in the same read a chance to run first.
        // Never wait for more input: the next complete line must be here.
        let wait = if prepared_generate.is_some() && reader.buffer().contains(&b'\n') {
            let (tx, rx) = std::sync::mpsc::channel::<()>();
            deferred = Some(tx);
            Some(rx)
        } else {
            None
        };
        let worker = std::thread::spawn(move || {
            if let Some(rx) = wait {
                let _ = rx.recv();
            }
            dispatch(&adapter, &writer, &id, &method, &params, prepared_generate);
        });
        request_threads.push((bytes, worker));
    }
    for (_, handle) in request_threads {
        let _ = handle.join();
    }
}

enum RequestLine {
    Line(String),
    Eof,
    Oversized,
    InvalidUtf8,
    Io(String),
}

/// Read one request line capped at MAX_REQUEST_LINE_BYTES. An oversized
/// line is discarded through its newline so the stream resynchronizes.
fn read_request_line(reader: &mut BufReader<std::io::StdinLock<'_>>) -> RequestLine {
    let mut out: Vec<u8> = Vec::new();
    let mut oversized = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(e) => return RequestLine::Io(e.to_string()),
        };
        if available.is_empty() {
            if oversized {
                return RequestLine::Oversized;
            }
            return if out.is_empty() {
                RequestLine::Eof
            } else {
                finish_line(out)
            };
        }
        match available.iter().position(|b| *b == b'\n') {
            Some(pos) => {
                if !oversized {
                    if out.len() + pos > MAX_REQUEST_LINE_BYTES {
                        oversized = true;
                    } else {
                        out.extend_from_slice(&available[..pos]);
                    }
                }
                reader.consume(pos + 1);
                return if oversized {
                    RequestLine::Oversized
                } else {
                    finish_line(out)
                };
            }
            None => {
                if !oversized {
                    if out.len() + available.len() > MAX_REQUEST_LINE_BYTES {
                        oversized = true;
                        out.clear();
                    } else {
                        out.extend_from_slice(available);
                    }
                }
                let consumed = available.len();
                reader.consume(consumed);
            }
        }
    }
}

fn finish_line(mut out: Vec<u8>) -> RequestLine {
    if out.last() == Some(&b'\r') {
        out.pop();
    }
    match String::from_utf8(out) {
        Ok(text) => RequestLine::Line(text),
        Err(_) => RequestLine::InvalidUtf8,
    }
}

fn result_response(id: &Value, result: Value) -> Value {
    json::obj(vec![("id", id.clone()), ("result", result)])
}

fn error_response(id: &Value, error: &RpcError) -> Value {
    json::obj(vec![
        ("id", id.clone()),
        (
            "error",
            json::obj(vec![
                ("name", Value::String(error.name.clone())),
                ("detail", Value::String(error.detail.clone())),
            ]),
        ),
    ])
}

fn dispatch(
    adapter: &Arc<Adapter<AnyBackend>>,
    writer: &Writer,
    id: &Value,
    method: &str,
    params: &Value,
    prepared_generate: Option<GenerateRequest>,
) {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle(adapter, writer, id, method, params, prepared_generate)
    }));
    match outcome {
        Ok(Ok(result)) => write_line(writer, &result_response(id, result)),
        Ok(Err(error)) => write_line(writer, &error_response(id, &error)),
        Err(_) => write_line(
            writer,
            &error_response(
                id,
                &RpcError::new("internal_panic", "handler panicked".into()),
            ),
        ),
    }
}

fn handle(
    adapter: &Arc<Adapter<AnyBackend>>,
    writer: &Writer,
    id: &Value,
    method: &str,
    params: &Value,
    prepared_generate: Option<GenerateRequest>,
) -> Result<Value, RpcError> {
    match method {
        "describe_capabilities" => {
            let caps = adapter.describe_capabilities();
            Ok(json::obj(vec![
                ("engine_version", Value::String(caps.engine_version)),
                ("contract_version", Value::String(caps.contract_version)),
                (
                    "model_architectures",
                    Value::Array(
                        caps.model_architectures
                            .into_iter()
                            .map(Value::String)
                            .collect(),
                    ),
                ),
                (
                    "quantization_formats",
                    Value::Array(
                        caps.quantization_formats
                            .into_iter()
                            .map(Value::String)
                            .collect(),
                    ),
                ),
                ("cpu_only_supported", Value::Bool(caps.cpu_only_supported)),
                ("gpu_optional", Value::Bool(caps.gpu_optional)),
            ]))
        }
        "get_hardware_profile" | "hardware" => {
            let profile = adapter.get_hardware_profile();
            Ok(json::obj(vec![
                ("architecture", Value::String(profile.architecture)),
                ("logical_cores", Value::UInt(profile.logical_cores as u64)),
                ("total_ram_bytes", Value::UInt(profile.total_ram_bytes)),
                (
                    "available_ram_bytes",
                    Value::UInt(profile.available_ram_bytes),
                ),
                (
                    "memory_limit_bytes",
                    Value::UInt(profile.memory_limit_bytes),
                ),
                ("cpu_tier", Value::String(profile.cpu_tier)),
                (
                    "cpu_features",
                    Value::Array(profile.cpu_features.into_iter().map(Value::String).collect()),
                ),
            ]))
        }
        "get_resource_status" | "resource" => {
            let status = adapter.get_resource_status();
            Ok(json::obj(vec![
                ("capacity_bytes", Value::UInt(status.capacity_bytes)),
                ("headroom_bytes", Value::UInt(status.headroom_bytes)),
                ("reserved_bytes", Value::UInt(status.reserved_bytes)),
                ("committed_bytes", Value::UInt(status.committed_bytes)),
                ("reclaimable_bytes", Value::UInt(status.reclaimable_bytes)),
                ("available_bytes", Value::UInt(status.available_bytes)),
            ]))
        }
        "register_model" | "register" => {
            let model_id = req_str(params, "model_id")?;
            let artifact_path = PathBuf::from(req_str(params, "artifact_path")?);
            let artifact_size = opt_u64(params, "artifact_size_bytes", 0)?;
            let identity = parse_identity(params)?;
            let outcome =
                adapter.register_model(&model_id, identity, &artifact_path, artifact_size);
            Ok(json::obj(vec![
                ("model_id", Value::String(outcome.model_id)),
                ("admitted", Value::Bool(outcome.admitted)),
                ("refusal_reason", Value::String(outcome.refusal_reason)),
            ]))
        }
        "load_model" | "load" => {
            let model_id = req_str(params, "model_id")?;
            let resident = adapter.load_model(&model_id)?;
            Ok(json::obj(vec![("resident", Value::Bool(resident))]))
        }
        "unload_model" | "unload" => {
            let model_id = req_str(params, "model_id")?;
            let unloaded = adapter.unload_model(&model_id)?;
            Ok(json::obj(vec![("unloaded", Value::Bool(unloaded))]))
        }
        "generate" => {
            let request = prepared_generate
                .ok_or_else(|| invalid_params("generate request was not prepared".into()))?;
            let response = adapter.generate(&request)?;
            Ok(generate_result(&response.request_id, &response.token_ids, &response.finish_reason))
        }
        "generate_stream" => {
            let request = prepared_generate
                .ok_or_else(|| invalid_params("generate request was not prepared".into()))?;
            let writer = writer.clone();
            let event_id = id.clone();
            let mut on_event = move |event: GenerateEvent| {
                write_line(
                    &writer,
                    &json::obj(vec![
                        ("id", event_id.clone()),
                        (
                            "event",
                            json::obj(vec![
                                ("request_id", Value::String(event.request_id)),
                                ("token_id", Value::UInt(event.token_id as u64)),
                                ("finished", Value::Bool(event.finished)),
                                ("finish_reason", Value::String(event.finish_reason)),
                            ]),
                        ),
                    ]),
                );
            };
            let response = adapter.generate_stream(&request, &mut on_event)?;
            Ok(generate_result(&response.request_id, &response.token_ids, &response.finish_reason))
        }
        "cancel_request" | "cancel" => {
            let request_id = req_str(params, "request_id")?;
            let accepted = adapter.cancel_request(&request_id);
            Ok(json::obj(vec![(
                "cancellation_accepted",
                Value::Bool(accepted),
            )]))
        }
        "get_request_status" | "status" => {
            let request_id = req_str(params, "request_id")?;
            let state = adapter.request_status(&request_id);
            Ok(json::obj(vec![(
                "state",
                Value::String(state.as_str().to_string()),
            )]))
        }
        "tokenize" => {
            let model_id = opt_str(params, "model_id", "")?;
            let text = req_str(params, "text")?;
            let (token_ids, resolved) = adapter.tokenize(&model_id, &text)?;
            Ok(json::obj(vec![
                (
                    "token_ids",
                    Value::Array(token_ids.iter().map(|t| Value::UInt(*t as u64)).collect()),
                ),
                ("model_id", Value::String(resolved)),
            ]))
        }
        "detokenize" => {
            let model_id = opt_str(params, "model_id", "")?;
            let token_ids = opt_u32_array(params, "token_ids")?;
            let (text, resolved) = adapter.detokenize(&model_id, &token_ids)?;
            Ok(json::obj(vec![
                ("text", Value::String(text)),
                ("model_id", Value::String(resolved)),
            ]))
        }
        "health" => Ok(json::obj(vec![(
            "healthy",
            Value::Bool(adapter.health().healthy),
        )])),
        other => Err(RpcError::new(
            "unknown_method",
            format!("no such method {other:?}"),
        )),
    }
}

fn generate_result(request_id: &str, token_ids: &[u32], finish_reason: &str) -> Value {
    json::obj(vec![
        ("request_id", Value::String(request_id.to_string())),
        (
            "token_ids",
            Value::Array(token_ids.iter().map(|t| Value::UInt(*t as u64)).collect()),
        ),
        ("finish_reason", Value::String(finish_reason.to_string())),
    ])
}

fn req_str(params: &Value, key: &str) -> Result<String, RpcError> {
    params
        .get(key)
        .and_then(Value::as_str)
        .map(|s| s.to_string())
        .ok_or_else(|| invalid_params(format!("\"{key}\" must be a string")))
}

fn opt_str(params: &Value, key: &str, default: &str) -> Result<String, RpcError> {
    match params.get(key) {
        None => Ok(default.to_string()),
        Some(value) => value
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| invalid_params(format!("\"{key}\" must be a string"))),
    }
}

fn opt_u64(params: &Value, key: &str, default: u64) -> Result<u64, RpcError> {
    match params.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| invalid_params(format!("\"{key}\" must be an unsigned integer"))),
    }
}

fn opt_i64(params: &Value, key: &str, default: i64) -> Result<i64, RpcError> {
    match params.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_i64()
            .ok_or_else(|| invalid_params(format!("\"{key}\" must be an integer"))),
    }
}

fn opt_u32_array(params: &Value, key: &str) -> Result<Vec<u32>, RpcError> {
    match params.get(key) {
        None => Ok(Vec::new()),
        Some(value) => {
            let items = value
                .as_array()
                .ok_or_else(|| invalid_params(format!("\"{key}\" must be an array")))?;
            items
                .iter()
                .map(|item| {
                    item.as_u32().ok_or_else(|| {
                        invalid_params(format!("\"{key}\" entries must be unsigned integers"))
                    })
                })
                .collect()
        }
    }
}

fn parse_identity(params: &Value) -> Result<ModelIdentity, RpcError> {
    // Identity fields live under "identity" (proto shape); flat fields at
    // params level are accepted as a convenience.
    let identity = params.get("identity").unwrap_or(params);
    let fingerprint = if let Some(hex) = identity.get("weight_fingerprint_hex") {
        let hex = hex
            .as_str()
            .ok_or_else(|| invalid_params("\"weight_fingerprint_hex\" must be a string".into()))?;
        parse_fingerprint_hex(hex)?
    } else if let Some(array) = identity.get("weight_fingerprint") {
        let items = array
            .as_array()
            .ok_or_else(|| invalid_params("\"weight_fingerprint\" must be an array".into()))?;
        if items.len() != 32 {
            return Err(invalid_params(
                "\"weight_fingerprint\" must have 32 bytes".into(),
            ));
        }
        let mut out = [0u8; 32];
        for (i, item) in items.iter().enumerate() {
            let byte = item
                .as_u64()
                .filter(|b| *b <= 255)
                .ok_or_else(|| invalid_params("\"weight_fingerprint\" bytes must be 0..=255".into()))?;
            out[i] = byte as u8;
        }
        out
    } else {
        return Err(invalid_params(
            "identity needs \"weight_fingerprint_hex\" (64 hex) or \"weight_fingerprint\" (32 bytes)"
                .into(),
        ));
    };
    Ok(ModelIdentity {
        architecture: req_str(identity, "architecture")?,
        model_version: req_str(identity, "model_version")?,
        weight_fingerprint: fingerprint,
        tokenizer_identity: req_str(identity, "tokenizer_identity")?,
        precision: req_str(identity, "precision")?,
        max_context_tokens: {
            let value = identity
                .get("max_context_tokens")
                .and_then(Value::as_u32)
                .ok_or_else(|| {
                    invalid_params("\"max_context_tokens\" must be an unsigned integer".into())
                })?;
            value
        },
    })
}

fn parse_fingerprint_hex(hex: &str) -> Result<[u8; 32], RpcError> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(invalid_params(
            "\"weight_fingerprint_hex\" must be 64 hex characters".into(),
        ));
    }
    let digit = |b: u8| -> Result<u8, RpcError> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(invalid_params(
                "\"weight_fingerprint_hex\" must be hex".into(),
            )),
        }
    };
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (digit(bytes[2 * i])? << 4) | digit(bytes[2 * i + 1])?;
    }
    Ok(out)
}

fn parse_generate_request(params: &Value) -> Result<GenerateRequest, RpcError> {
    let sampling = match params.get("sampling") {
        None => SamplingParams::default(),
        Some(s @ Value::Object(_)) => SamplingParams {
            temperature: opt_f32(s, "temperature", mt_anie_model_adapter::contract::MAX_TEMPERATURE)?,
            top_k: match s.get("top_k") {
                None => 0,
                Some(v) => v
                    .as_u32()
                    .ok_or_else(|| invalid_params("\"top_k\" must be an unsigned integer".into()))?,
            },
            top_p: opt_f32(s, "top_p", 1.0)?,
            seed: opt_u64(s, "seed", 0)?,
            greedy: match s.get("greedy") {
                None => true,
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| invalid_params("\"greedy\" must be a bool".into()))?,
            },
        },
        Some(_) => return Err(invalid_params("\"sampling\" must be an object".into())),
    };
    Ok(GenerateRequest {
        request_id: req_str(params, "request_id")?,
        model_id: opt_str(params, "model_id", "")?,
        prompt_token_ids: opt_u32_array(params, "prompt_token_ids")?,
        max_new_tokens: match params.get("max_new_tokens") {
            None => 0,
            Some(v) => v.as_u32().ok_or_else(|| {
                invalid_params("\"max_new_tokens\" must be an unsigned integer".into())
            })?,
        },
        sampling,
        stop_token_ids: opt_u32_array(params, "stop_token_ids")?,
        deadline_unix_ms: opt_i64(params, "deadline_unix_ms", 0)?,
        security_scope: opt_str(params, "security_scope", "")?,
    })
}

fn opt_f32(params: &Value, key: &str, max: f32) -> Result<f32, RpcError> {
    let Some(value) = params.get(key) else {
        return Ok(0.0);
    };
    let number = value.as_f64()
        .ok_or_else(|| invalid_params(format!("\"{key}\" must be a number")))?;
    // Preserve out-of-range values across narrowing. The adapter must
    // issue the refusal after reserving the id, including for streams.
    let rounded = number as f32;
    if number < 0.0 && rounded == 0.0 {
        return Ok(rounded.next_down());
    }
    if number > f64::from(max) && rounded == max {
        return Ok(rounded.next_up());
    }
    Ok(rounded)
}

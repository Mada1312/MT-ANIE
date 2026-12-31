//! Generation backends behind the adapter.
//!
//! All `Backend` methods take `&self`: backends use interior locking so a
//! generate in flight on one thread can be cancelled from another thread
//! (or from inside the `on_event` callback) without borrow conflicts.
//! `cancel` must never block behind a running `generate`.
//!
//! ProcessBackend: sidecar child process speaking JSON-lines on
//! stdin/stdout. This is OUR adapter-side protocol, defined here; it is
//! not claimed to be any engine's native interface. A thin shim on the
//! engine side (or a direct implementation once its interface is
//! confirmed) completes the link.
//!
//! Protocol (one JSON object per line, strict parsing — see `crate::json`):
//!
//! Adapter → child:
//! - Load:     `{"load_model":"<model_id>","artifact_path":"<path>",
//!              "op_id":"op-<n>"}`
//! - Unload:   `{"unload_model":"<model_id>","op_id":"op-<n>"}`
//! - Generate: `{"request_id":"..","model_id":"..","prompt_token_ids":[..],
//!              "max_new_tokens":N,"stop_token_ids":[..],"temperature":f,
//!              "top_k":n,"top_p":f,"seed":n,"greedy":bool}`
//! - Cancel:   `{"cancel":"<request_id>"}`
//!
//! Child → adapter:
//! - Load ack:   `{"loaded":true,"model_id":"<model_id>","op_id":"op-<n>"}`
//!   (or `{"loaded":false,"model_id":"..","op_id":"op-<n>","error":".."}`),
//!   within the load ack timeout (default 5 s), else the child is
//!   recycled and the load is refused with `backend_load_timeout`. The
//!   ack MUST echo the `op_id` of the load/unload it answers: a stale or
//!   duplicated ack from an earlier operation is ignored and can never
//!   make a refused load look successful. A child that never echoes
//!   `op_id` simply times out and is recycled.
//! - Unload ack: `{"unloaded":true,"model_id":"<model_id>","op_id":"op-<n>"}`
//!   (same timeout and op_id rule).
//! - Token event:    `{"request_id":"..","token_id":N}` with `N < 259`.
//! - Finished event: `{"request_id":"..","finished":true,
//!   "finish_reason":"stop|length|cancelled|failed"}`.
//! - Error event:    `{"request_id":"..","error":".."}`.
//!
//! Frame isolation and validation rules enforced by ProcessBackend:
//! - Every generate event MUST carry `request_id`. Frames whose
//!   `request_id` does not match the in-flight request are ignored
//!   (stale leftovers can never leak into the next request).
//! - `{"finished":false}` without a token is NOT a finish; it is a
//!   protocol violation. Error text containing "finished" is an error,
//!   never a success. `finish_reason` must be one of
//!   stop|length|cancelled|failed; `failed` is an error refusal
//!   (`backend_failed`), never a completed response.
//! - Token ids must be `< 259` (BYTE_VOCAB) and the token count must not
//!   exceed `max_new_tokens`.
//! - Unknown keys, malformed JSON, missing `request_id`, oversized lines
//!   (> 256 KiB) and any other shape deviation are a typed refusal
//!   `backend_protocol_violation`.
//! - On cancel, deadline, protocol violation, backend failure or child
//!   exit, the child process GROUP is killed and recycled (on Unix the
//!   child is spawned in its own session via `setsid`, so grandchildren
//!   it spawned die with it instead of surviving with the pipes): the
//!   next operation respawns it lazily (and re-sends the stored load
//!   line, so residency survives recycling transparently; that auto-
//!   reload itself respects the request deadline/cancellation). No
//!   leftover frame can leak.
//! - A silent child cannot block past a deadline/cancel, and a child
//!   that stops reading its stdin cannot wedge `generate`, `cancel` or
//!   the server: stdin is written by a dedicated writer thread fed by a
//!   bounded channel, callers poll for write completion against their
//!   deadline/cancellation and recycle (kill) the child when it expires,
//!   and `cancel` is a non-blocking try-send that never waits behind a
//!   blocked write.
//! - Child output is bounded while idle: stdout is read by a persistent
//!   reader thread per child generation feeding a bounded channel
//!   (16 lines, each ≤ 256 KiB) that `generate` polls with a 5 ms
//!   timeout. A child spewing output nobody is consuming fills the
//!   channel and its pipe and then blocks, instead of growing adapter
//!   memory without limit.

mod frames;
use frames::Ack;

use crate::contract::{GenerateEvent, GenerateRequest, Refusal, BYTE_VOCAB};
use crate::json::{self, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Lock recovering from poisoning: a panicked holder must not wedge the
/// adapter for every later call.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub trait Backend: Send + Sync {
    /// Run one generation, emitting token events (finished=false) through
    /// `on_event`. Returns the finish_reason: stop|length|cancelled.
    /// Returning "failed" or any other string is treated by the adapter
    /// as a failure / protocol violation, never as completion.
    /// `cancelled()` must be polled regularly; when it turns true the
    /// backend should stop promptly and return Ok("cancelled").
    fn generate(
        &self,
        request: &GenerateRequest,
        cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal>;

    /// Best-effort cancellation signal for an in-flight request. Must not
    /// block behind a running generate.
    fn cancel(&self, _request_id: &str) {}

    fn healthy(&self) -> bool {
        true
    }

    /// Load `model_id` from the verified artifact at `artifact_path`.
    /// Called by the adapter only after the artifact size + SHA-256 pin
    /// has been re-verified; `artifact_size`/`fingerprint` are that pin,
    /// so a backend that reloads later (e.g. after a child recycle) can
    /// re-verify before trusting the path again.
    fn load(
        &self,
        _model_id: &str,
        _artifact_path: &Path,
        _artifact_size: u64,
        _fingerprint: &[u8; 32],
    ) -> Result<(), Refusal> {
        Ok(())
    }

    fn unload(&self, _model_id: &str) -> Result<(), Refusal> {
        Ok(())
    }
}

/// Deterministic test backend: emits a fixed token sequence, honoring
/// stop tokens, max_new_tokens and cancellation between tokens. Records
/// load/unload calls (with artifact paths) and generate call count so
/// tests can prove what the backend actually received.
pub struct MockBackend {
    pub tokens: Vec<u32>,
    pub delay_per_token: Duration,
    loaded: Mutex<Vec<(String, PathBuf)>>,
    unloaded: Mutex<Vec<String>>,
    generate_calls: Mutex<u64>,
}

impl MockBackend {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            delay_per_token: Duration::ZERO,
            loaded: Mutex::new(Vec::new()),
            unloaded: Mutex::new(Vec::new()),
            generate_calls: Mutex::new(0),
        }
    }

    pub fn with_delay(mut self, delay_per_token: Duration) -> Self {
        self.delay_per_token = delay_per_token;
        self
    }

    /// Every (model_id, artifact_path) passed to `load`, in order.
    pub fn loaded(&self) -> Vec<(String, PathBuf)> {
        lock(&self.loaded).clone()
    }

    pub fn unloaded(&self) -> Vec<String> {
        lock(&self.unloaded).clone()
    }

    pub fn generate_calls(&self) -> u64 {
        *lock(&self.generate_calls)
    }
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl Backend for MockBackend {
    fn generate(
        &self,
        request: &GenerateRequest,
        cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal> {
        *lock(&self.generate_calls) += 1;
        let mut emitted = 0u32;
        for token in &self.tokens {
            if cancelled() {
                return Ok("cancelled".into());
            }
            if emitted >= request.max_new_tokens {
                return Ok("length".into());
            }
            on_event(GenerateEvent {
                request_id: request.request_id.clone(),
                token_id: *token,
                finished: false,
                finish_reason: String::new(),
            });
            emitted += 1;
            if request.stop_token_ids.contains(token) {
                return Ok("stop".into());
            }
            if emitted >= request.max_new_tokens {
                return Ok("length".into());
            }
            // Sleep in small slices so cancellation stays responsive.
            let mut remaining = self.delay_per_token;
            while remaining > Duration::ZERO {
                if cancelled() {
                    return Ok("cancelled".into());
                }
                let slice = remaining.min(Duration::from_millis(2));
                std::thread::sleep(slice);
                remaining -= slice;
            }
        }
        Ok(if emitted >= request.max_new_tokens {
            "length".into()
        } else {
            "stop".into()
        })
    }

    fn load(
        &self,
        model_id: &str,
        artifact_path: &Path,
        _artifact_size: u64,
        _fingerprint: &[u8; 32],
    ) -> Result<(), Refusal> {
        lock(&self.loaded).push((model_id.to_string(), artifact_path.to_path_buf()));
        Ok(())
    }

    fn unload(&self, model_id: &str) -> Result<(), Refusal> {
        lock(&self.unloaded).push(model_id.to_string());
        Ok(())
    }
}

const MAX_EVENT_LINE_BYTES: usize = 256 * 1024;
/// Bounded stdout queue: at most this many unread child lines are held
/// in adapter memory (≤ 16 × 256 KiB worst case, in practice token
/// lines are tens of bytes). Beyond it the reader blocks, the pipe
/// fills, and the child blocks writing instead of growing our memory.
const STDOUT_QUEUE_LINES: usize = 16;
/// Bounded stdin queue for the writer thread.
const STDIN_QUEUE_LINES: usize = 16;
const POLL_INTERVAL: Duration = Duration::from_millis(5);
pub const DEFAULT_LOAD_ACK_TIMEOUT: Duration = Duration::from_secs(5);

enum LineMsg {
    Line(String),
    Eof,
    Oversized,
    Io(String),
}

struct WriteMsg {
    line: String,
    /// Completion report for callers that must know the line was
    /// written (generate/load/unload). `cancel` sends with `None`:
    /// fire-and-forget, never blocking.
    ack: Option<mpsc::Sender<Result<(), String>>>,
}

/// One generation of the child process. No lock is ever held across a
/// blocking pipe operation: stdin is owned by a writer thread fed
/// through a bounded channel, stdout by a reader thread feeding a
/// bounded channel, and `cancel` is a non-blocking try-send, so a
/// child that stops reading stdin (or spews stdout) cannot wedge
/// `generate`, `cancel`, or the server.
struct ChildGen {
    writer_tx: mpsc::SyncSender<WriteMsg>,
    child: Mutex<Option<Child>>,
    rx: Mutex<mpsc::Receiver<LineMsg>>,
    reader: Mutex<Option<std::thread::JoinHandle<()>>>,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
    loaded_model: Mutex<Option<String>>,
}

impl ChildGen {
    fn alive(&self) -> bool {
        let mut slot = lock(&self.child);
        if let Some(child) = slot.as_mut() {
            if matches!(child.try_wait(), Ok(None)) {
                return true;
            }
            // A dead leader may have left descendants holding both pipes.
            kill_tree(child);
            *slot = None;
        }
        false
    }

    fn terminate(&self) {
        if let Some(mut child) = lock(&self.child).take() {
            kill_tree(&mut child);
        }
    }
}

impl Drop for ChildGen {
    fn drop(&mut self) {
        self.terminate();
    }
}

#[cfg(unix)]
extern "C" {
    fn setsid() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Kill the child and, on Unix, its whole process group (the child is
/// spawned with `setsid`, so its pid is its process-group id and any
/// grandchildren it spawned are in the group unless they explicitly
/// created their own session). Then reap the child.
fn kill_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id() as i32;
        if pid > 1 {
            // SAFETY: kill(2) with a negative pid targets the process
            // group; SIGKILL=9 on Linux/macOS. ESRCH (group already
            // gone) is fine and ignored.
            unsafe {
                kill(-pid, 9);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// (model_id, artifact_path, artifact_size, fingerprint pin)
type StoredLoad = (String, PathBuf, u64, [u8; 32]);

pub struct ProcessBackend {
    program: String,
    args: Vec<String>,
    current: Mutex<Option<Arc<ChildGen>>>,
    /// Serializes generate/load/unload against each other. `cancel` and
    /// `healthy` never take it, so cancellation cannot block behind a
    /// running generate.
    op_lock: Mutex<()>,
    /// Last successfully loaded (model_id, artifact_path, size,
    /// fingerprint pin); re-sent after a recycle so residency survives
    /// child respawn. The pin is re-verified before any auto-reload.
    stored_load: Mutex<Option<StoredLoad>>,
    load_ack_timeout: Duration,
    /// Monotonic load/unload operation id; acks must echo it, so a
    /// stale duplicated ack can never satisfy a later operation.
    next_op_id: AtomicU64,
}

impl ProcessBackend {
    pub fn spawn(program: &str, args: &[&str]) -> Result<Self, Refusal> {
        let backend = Self {
            program: program.to_string(),
            args: args.iter().map(|a| a.to_string()).collect(),
            current: Mutex::new(None),
            op_lock: Mutex::new(()),
            stored_load: Mutex::new(None),
            load_ack_timeout: DEFAULT_LOAD_ACK_TIMEOUT,
            next_op_id: AtomicU64::new(1),
        };
        // Spawn eagerly so a bad program fails here, not on first use.
        // Later generations respawn lazily after a recycle.
        backend.ensure_child()?;
        Ok(backend)
    }

    pub fn with_load_ack_timeout(mut self, timeout: Duration) -> Self {
        self.load_ack_timeout = timeout;
        self
    }

    fn spawn_child(&self) -> Result<Arc<ChildGen>, Refusal> {
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Own session/process group, so recycle can kill the whole
            // tree (grandchildren included), not just the direct child.
            // SAFETY: setsid is async-signal-safe and the closure does
            // nothing else between fork and exec.
            unsafe {
                command.pre_exec(|| {
                    if setsid() == -1 {
                        Err(std::io::Error::last_os_error())
                    } else {
                        Ok(())
                    }
                });
            }
        }
        let mut child = command
            .spawn()
            .map_err(|e| Refusal::new("backend_spawn_failed", e.to_string()))?;
        let stdin = child.stdin.take().expect("stdin piped");
        let stdout = child.stdout.take().expect("stdout piped");
        let (tx, rx) = mpsc::sync_channel::<LineMsg>(STDOUT_QUEUE_LINES);
        let reader = std::thread::spawn(move || reader_loop(stdout, tx));
        let (writer_tx, writer_rx) = mpsc::sync_channel::<WriteMsg>(STDIN_QUEUE_LINES);
        let writer = std::thread::spawn(move || writer_loop(stdin, writer_rx));
        Ok(Arc::new(ChildGen {
            writer_tx,
            child: Mutex::new(Some(child)),
            rx: Mutex::new(rx),
            reader: Mutex::new(Some(reader)),
            writer: Mutex::new(Some(writer)),
            loaded_model: Mutex::new(None),
        }))
    }

    /// Current live child generation, respawning if recycled or exited.
    /// Callers hold `op_lock` (except the eager spawn in `spawn`).
    fn ensure_child(&self) -> Result<Arc<ChildGen>, Refusal> {
        let mut current = lock(&self.current);
        if let Some(gen) = current.as_ref() {
            let alive = gen.alive();
            if alive {
                return Ok(gen.clone());
            }
            // Exited between operations: drop it (Drop reaps) and respawn.
            *current = None;
        }
        let gen = self.spawn_child()?;
        *current = Some(gen.clone());
        Ok(gen)
    }

    fn current_child(&self) -> Option<Arc<ChildGen>> {
        lock(&self.current).clone()
    }

    /// Kill and forget this child generation (whole process group).
    /// The next operation respawns a fresh child, so no leftover frame
    /// can leak across requests and no grandchild survives.
    fn recycle(&self, gen: &Arc<ChildGen>) {
        {
            let mut current = lock(&self.current);
            if let Some(existing) = current.as_ref() {
                if Arc::ptr_eq(existing, gen) {
                    *current = None;
                }
            }
        }
        // Detach reader/writer threads (they end when the killed
        // group's pipes close).
        let _ = lock(&gen.reader).take();
        let _ = lock(&gen.writer).take();
        gen.terminate();
    }

    /// Queue one line for the writer thread and wait until it is
    /// actually written, polling `stop` (deadline/cancellation/timeout)
    /// throughout. Returns Ok(true) when written, Ok(false) when `stop`
    /// fired first — the caller then recycles the child, which kills
    /// the process group and unblocks the writer thread. A child that
    /// stops reading stdin therefore cannot wedge the caller: the
    /// write blocks only the writer thread, never this one, and never
    /// `cancel` (a non-blocking try-send, see `send_cancel_line`).
    fn send_line(
        &self,
        gen: &Arc<ChildGen>,
        line: String,
        stop: &dyn Fn() -> bool,
    ) -> Result<bool, Refusal> {
        let (ack_tx, ack_rx) = mpsc::channel::<Result<(), String>>();
        let mut msg = WriteMsg {
            line,
            ack: Some(ack_tx),
        };
        loop {
            if stop() {
                return Ok(false);
            }
            match gen.writer_tx.try_send(msg) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Full(returned)) => {
                    if stop() {
                        return Ok(false);
                    }
                    msg = returned;
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Err(Refusal::new(
                        "backend_write_failed",
                        "child stdin writer thread ended".into(),
                    ));
                }
            }
        }
        loop {
            match ack_rx.recv_timeout(POLL_INTERVAL) {
                Ok(Ok(())) => return Ok(true),
                Ok(Err(e)) => return Err(Refusal::new("backend_write_failed", e)),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if !gen.alive() {
                        return Err(Refusal::new("backend_exited", "child exited while writing".into()));
                    }
                    if stop() {
                        return Ok(false);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(Refusal::new(
                        "backend_write_failed",
                        "child stdin writer thread ended".into(),
                    ));
                }
            }
        }
    }

    /// Fire-and-forget cancel line: never blocks, even if the stdin
    /// queue is full or the child is not reading. The generate side's
    /// cancellation poll recycles the child regardless, so a dropped
    /// courtesy cancel line loses nothing.
    fn send_cancel_line(&self, gen: &Arc<ChildGen>, request_id: &str) {
        let line = json::serialize(&json::obj(vec![(
            "cancel",
            Value::String(request_id.to_string()),
        )]));
        let _ = gen.writer_tx.try_send(WriteMsg { line, ack: None });
    }

    fn violation(&self, gen: &Arc<ChildGen>, detail: String) -> Refusal {
        self.recycle(gen);
        Refusal::new("backend_protocol_violation", detail)
    }

    fn next_op_id(&self) -> String {
        format!("op-{}", self.next_op_id.fetch_add(1, Ordering::SeqCst))
    }

    /// Send a load line and wait for its ack. Caller holds `op_lock`.
    /// `stop` (request deadline/cancellation for auto-reload; never for
    /// an explicit load) is honored during both the write and the ack
    /// wait: Ok(false) means stopped, and the child has been recycled
    /// so no late ack can leak into a later operation.
    fn load_locked(
        &self,
        gen: &Arc<ChildGen>,
        model_id: &str,
        artifact_path: &Path,
        artifact_size: u64,
        fingerprint: &[u8; 32],
        stop: &dyn Fn() -> bool,
    ) -> Result<bool, Refusal> {
        let op_id = self.next_op_id();
        let line = json::serialize(&json::obj(vec![
            ("load_model", Value::String(model_id.to_string())),
            (
                "artifact_path",
                Value::String(artifact_path.to_string_lossy().into_owned()),
            ),
            ("op_id", Value::String(op_id.clone())),
        ]));
        let budget_start = Instant::now();
        let send_stop = || stop() || budget_start.elapsed() >= self.load_ack_timeout;
        match self.send_line(gen, line, &send_stop) {
            Ok(true) => {}
            Ok(false) => {
                self.recycle(gen);
                if stop() {
                    return Ok(false);
                }
                return Err(Refusal::new(
                    "backend_load_timeout",
                    format!(
                        "load line for {model_id} not written within {:?} (child not reading stdin)",
                        self.load_ack_timeout
                    ),
                ));
            }
            Err(e) => {
                self.recycle(gen);
                return Err(e);
            }
        }
        let ack = Ack {
            field: "loaded", model_id, op_id: &op_id,
            artifact: Some(artifact_path), started: budget_start,
        };
        if !self.wait_ack(gen, ack, stop)? {
            return Ok(false);
        }
        *lock(&gen.loaded_model) = Some(model_id.to_string());
        *lock(&self.stored_load) = Some((
            model_id.to_string(),
            artifact_path.to_path_buf(),
            artifact_size,
            *fingerprint,
        ));
        Ok(true)
    }

    /// Wait for `{"<field>":true,"model_id":"..","op_id":"<op_id>"}`.
    /// Frames carrying a `request_id` are stale generate events and are
    /// ignored; ack frames whose `op_id` does not match this operation
    /// (stale/duplicated acks from earlier operations, or acks with no
    /// op_id at all) are ignored and can never satisfy or refuse this
    /// operation. `stop` is polled throughout: Ok(false) means stopped
    /// (child recycled). Any other deviation, EOF, or the ack timeout
    /// recycles the child and errors.
    fn wait_ack(
        &self,
        gen: &Arc<ChildGen>,
        ack: Ack<'_>,
        stop: &dyn Fn() -> bool,
    ) -> Result<bool, Refusal> {
        let Ack { field, model_id, op_id, started, .. } = ack;
        let rx = lock(&gen.rx);
        loop {
            if stop() {
                drop(rx);
                self.recycle(gen);
                return Ok(false);
            }
            let remaining = self.load_ack_timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                drop(rx);
                self.recycle(gen);
                return Err(Refusal::new(
                    "backend_load_timeout",
                    format!("no {field} ack for {model_id} within {:?}", self.load_ack_timeout),
                ));
            }
            match rx.recv_timeout(remaining.min(POLL_INTERVAL * 4)) {
                Ok(LineMsg::Line(line)) => {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let value = match json::parse(&line) {
                        Ok(v) => v,
                        Err(e) => {
                            drop(rx);
                            return Err(self.violation(gen, format!("malformed ack line: {e}")));
                        }
                    };
                    if value.get("request_id").is_some() {
                        continue; // stale generate frame; ignore
                    }
                    // Stale/duplicated ack for another operation (or an
                    // ack with no op_id): ignore it outright. It must
                    // never make this operation succeed or fail.
                    if value.get("op_id").and_then(Value::as_str) != Some(op_id) {
                        continue;
                    }
                    if stop() || started.elapsed() >= self.load_ack_timeout {
                        continue;
                    }
                    if !ack.valid_fields(&value) {
                        drop(rx);
                        return Err(self.violation(gen, "invalid or contradictory ack fields".into()));
                    }
                    let acked = value.get(field).and_then(Value::as_bool);
                    let ack_model = value.get("model_id").and_then(Value::as_str);
                    match (acked, ack_model) {
                        (Some(true), Some(m)) if m == model_id => return Ok(true),
                        (Some(false), Some(m)) if m == model_id => {
                            let detail = value
                                .get("error")
                                .and_then(Value::as_str)
                                .unwrap_or("child refused load/unload")
                                .to_string();
                            drop(rx);
                            self.recycle(gen);
                            return Err(Refusal::new("backend_load_failed", detail));
                        }
                        _ => {
                            drop(rx);
                            return Err(self.violation(
                                gen,
                                format!("ack line missing/mismatched {field}/model_id"),
                            ));
                        }
                    }
                }
                Ok(LineMsg::Eof) => {
                    drop(rx);
                    self.recycle(gen);
                    return Err(Refusal::new(
                        "backend_exited",
                        "child closed stdout before ack".into(),
                    ));
                }
                Ok(LineMsg::Oversized) => {
                    drop(rx);
                    return Err(self.violation(gen, "ack line exceeds 256 KiB".into()));
                }
                Ok(LineMsg::Io(e)) => {
                    drop(rx);
                    self.recycle(gen);
                    return Err(Refusal::new("backend_read_failed", e));
                }
                Err(mpsc::RecvTimeoutError::Timeout) if gen.alive() => continue,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    drop(rx);
                    self.recycle(gen);
                    return Err(Refusal::new("backend_exited", "child leader exited".into()));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    drop(rx);
                    self.recycle(gen);
                    return Err(Refusal::new(
                        "backend_exited",
                        "child stdout reader ended before ack".into(),
                    ));
                }
            }
        }
    }
}

impl Backend for ProcessBackend {
    fn generate(
        &self,
        request: &GenerateRequest,
        cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal> {
        // Queue behind any in-flight operation, but honor deadline/
        // cancellation while queued: a queued request whose deadline
        // passes or that is cancelled returns "cancelled" promptly
        // and is never sent to the child.
        let _op = loop {
            match self.op_lock.try_lock() {
                Ok(guard) => break guard,
                Err(std::sync::TryLockError::WouldBlock) => {
                    if cancelled() {
                        return Ok("cancelled".into());
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
            }
        };
        if cancelled() {
            return Ok("cancelled".into());
        }
        let gen = self.ensure_child()?;

        // After a recycle the fresh child has nothing loaded: re-send the
        // stored load line for this model before generating.
        let already_loaded =
            lock(&gen.loaded_model).as_deref() == Some(request.model_id.as_str());
        if !already_loaded {
            let stored = lock(&self.stored_load).clone();
            if let Some((model_id, path, size, fingerprint)) = stored {
                if model_id == request.model_id {
                    // Auto-reload after a recycle: re-verify the pin
                    // first, so an artifact changed since load is never
                    // silently loaded by the respawned child.
                    let meta = path.metadata()
                        .map_err(|_| Refusal::new("artifact_not_found", model_id.clone()))?;
                    if !meta.is_file() {
                        return Err(Refusal::new("artifact_not_file", model_id));
                    }
                    if meta.len() != size {
                        return Err(Refusal::new("artifact_size_mismatch", model_id));
                    }
                    let Some((digest, actual_size)) = crate::sha256::hash_until(&path, cancelled)
                        .map_err(|_| Refusal::new("artifact_unreadable", model_id.clone()))?
                    else {
                        return Ok("cancelled".into());
                    };
                    if actual_size != size {
                        return Err(Refusal::new("artifact_size_mismatch", model_id));
                    }
                    if digest != fingerprint {
                        return Err(Refusal::new("artifact_hash_mismatch", model_id));
                    }
                    // Auto-reload honors this request's deadline/
                    // cancellation, in the write and the ack wait.
                    if !self.load_locked(&gen, &model_id, &path, size, &fingerprint, cancelled)? {
                        return Ok("cancelled".into());
                    }
                }
            }
        }

        let Some(line) = frames::generate_line(request, cancelled) else {
            return Ok("cancelled".into());
        };
        match self.send_line(&gen, line, cancelled) {
            Ok(true) => {}
            Ok(false) => {
                // Deadline/cancel while the (possibly huge) generate
                // line was still being written to a child that stopped
                // reading stdin: kill the group, report cancelled.
                self.recycle(&gen);
                return Ok("cancelled".into());
            }
            Err(e) => {
                self.recycle(&gen);
                return Err(e);
            }
        }

        let rx = lock(&gen.rx);
        let mut emitted: u32 = 0;
        loop {
            if cancelled() {
                // Courtesy cancel line, then kill+recycle: a leftover
                // frame from this request can never reach the next one.
                drop(rx);
                self.send_cancel_line(&gen, &request.request_id);
                self.recycle(&gen);
                return Ok("cancelled".into());
            }
            match rx.recv_timeout(POLL_INTERVAL) {
                Ok(LineMsg::Line(line)) => {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let value = match json::parse(&line) {
                        Ok(v) => v,
                        Err(e) => {
                            drop(rx);
                            return Err(
                                self.violation(&gen, format!("malformed event line: {e}"))
                            );
                        }
                    };
                    if cancelled() {
                        drop(rx);
                        self.recycle(&gen);
                        return Ok("cancelled".into());
                    }
                    let pairs = match value.as_object() {
                        Some(p) => p,
                        None => {
                            drop(rx);
                            return Err(
                                self.violation(&gen, "event line is not a JSON object".into())
                            );
                        }
                    };
                    // Stale load/unload acks are not generate events:
                    // ignore them instead of failing this request.
                    if value.get("request_id").is_none()
                        && (value.get("loaded").is_some() || value.get("unloaded").is_some())
                    {
                        continue;
                    }
                    // Frame isolation: events must carry request_id, and
                    // frames for any other request are ignored outright.
                    match value.get("request_id").and_then(Value::as_str) {
                        Some(id) if id == request.request_id => {}
                        Some(_) => continue,
                        None => {
                            drop(rx);
                            return Err(self.violation(
                                &gen,
                                "event line missing string request_id".into(),
                            ));
                        }
                    }
                    for (key, _) in pairs {
                        if !matches!(
                            key.as_str(),
                            "request_id" | "token_id" | "finished" | "finish_reason" | "error"
                        ) {
                            drop(rx);
                            return Err(
                                self.violation(&gen, format!("unknown key {key:?} in event"))
                            );
                        }
                    }
                    if let Some(error) = value.get("error") {
                        let detail = error.as_str().unwrap_or("child reported error");
                        let detail = detail.to_string();
                        drop(rx);
                        self.recycle(&gen);
                        return Err(Refusal::new("backend_failed", detail));
                    }
                    let finished = value.get("finished");
                    match (value.get("token_id"), finished) {
                        (Some(token_value), finished_value) => {
                            if let Some(f) = finished_value {
                                if f.as_bool() != Some(false) {
                                    drop(rx);
                                    return Err(self.violation(
                                        &gen,
                                        "token event with finished != false".into(),
                                    ));
                                }
                            }
                            if value.get("finish_reason").is_some() {
                                drop(rx);
                                return Err(self.violation(
                                    &gen,
                                    "token event carrying finish_reason".into(),
                                ));
                            }
                            let token = match token_value.as_u32() {
                                Some(t) if t < BYTE_VOCAB => t,
                                _ => {
                                    drop(rx);
                                    return Err(self.violation(
                                        &gen,
                                        format!(
                                            "token_id missing/not an integer/>= {BYTE_VOCAB}"
                                        ),
                                    ));
                                }
                            };
                            if emitted >= request.max_new_tokens {
                                drop(rx);
                                return Err(self.violation(
                                    &gen,
                                    format!(
                                        "child emitted more than max_new_tokens={}",
                                        request.max_new_tokens
                                    ),
                                ));
                            }
                            emitted += 1;
                            on_event(GenerateEvent {
                                request_id: request.request_id.clone(),
                                token_id: token,
                                finished: false,
                                finish_reason: String::new(),
                            });
                        }
                        (None, Some(finished_value)) => {
                            if finished_value.as_bool() != Some(true) {
                                // {"finished":false} is not a finish.
                                drop(rx);
                                return Err(self.violation(
                                    &gen,
                                    "event with finished != true and no token_id".into(),
                                ));
                            }
                            let reason = value
                                .get("finish_reason")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            match reason {
                                "cancelled" => {
                                    drop(rx);
                                    self.recycle(&gen);
                                    return Ok(reason.to_string());
                                }
                                "stop" | "length" => {
                                    return Ok(reason.to_string());
                                }
                                "failed" => {
                                    drop(rx);
                                    self.recycle(&gen);
                                    return Err(Refusal::new(
                                        "backend_failed",
                                        "child reported finish_reason=failed".into(),
                                    ));
                                }
                                other => {
                                    drop(rx);
                                    return Err(self.violation(
                                        &gen,
                                        format!("unknown finish_reason {other:?}"),
                                    ));
                                }
                            }
                        }
                        (None, None) => {
                            drop(rx);
                            return Err(self.violation(
                                &gen,
                                "event with neither token_id nor finished".into(),
                            ));
                        }
                    }
                }
                Ok(LineMsg::Eof) => {
                    drop(rx);
                    self.recycle(&gen);
                    return Err(Refusal::new(
                        "backend_exited",
                        "child closed stdout before finishing".into(),
                    ));
                }
                Ok(LineMsg::Oversized) => {
                    drop(rx);
                    return Err(self.violation(&gen, "event line exceeds 256 KiB".into()));
                }
                Ok(LineMsg::Io(e)) => {
                    drop(rx);
                    self.recycle(&gen);
                    return Err(Refusal::new("backend_read_failed", e));
                }
                Err(mpsc::RecvTimeoutError::Timeout) if gen.alive() => continue,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    drop(rx);
                    self.recycle(&gen);
                    return Err(Refusal::new("backend_exited", "child leader exited".into()));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    drop(rx);
                    self.recycle(&gen);
                    return Err(Refusal::new(
                        "backend_exited",
                        "child stdout reader ended before finishing".into(),
                    ));
                }
            }
        }
    }

    fn cancel(&self, request_id: &str) {
        // Non-blocking try-send to the writer queue: never blocks
        // behind a running generate or a child that stopped reading
        // stdin. The generate side polls its cancellation flag and
        // recycles the child regardless.
        if let Some(gen) = self.current_child() {
            self.send_cancel_line(&gen, request_id);
        }
    }

    fn healthy(&self) -> bool {
        match self.current_child() {
            // Recycled: next operation respawns lazily, so the backend is
            // usable. A present-but-exited child reports unhealthy until
            // the next operation respawns it.
            None => true,
            Some(gen) => gen.alive(),
        }
    }

    fn load(
        &self,
        model_id: &str,
        artifact_path: &Path,
        artifact_size: u64,
        fingerprint: &[u8; 32],
    ) -> Result<(), Refusal> {
        let _op = lock(&self.op_lock);
        let gen = self.ensure_child()?;
        // Explicit load: no request deadline, but the write and ack
        // wait are still bounded by the load ack timeout.
        self.load_locked(&gen, model_id, artifact_path, artifact_size, fingerprint, &|| false)?;
        Ok(())
    }

    fn unload(&self, model_id: &str) -> Result<(), Refusal> {
        let _op = lock(&self.op_lock);
        let Some(gen) = self.current_child() else {
            // Child already recycled: nothing is loaded anywhere.
            let mut stored = lock(&self.stored_load);
            if stored.as_ref().map(|(m, ..)| m.as_str()) == Some(model_id) {
                *stored = None;
            }
            return Ok(());
        };
        if !gen.alive() {
            self.recycle(&gen);
            let mut stored = lock(&self.stored_load);
            if stored.as_ref().map(|(m, ..)| m.as_str()) == Some(model_id) {
                *stored = None;
            }
            return Ok(());
        }
        let op_id = self.next_op_id();
        let line = json::serialize(&json::obj(vec![
            ("unload_model", Value::String(model_id.to_string())),
            ("op_id", Value::String(op_id.clone())),
        ]));
        let budget_start = Instant::now();
        let send_stop = || budget_start.elapsed() >= self.load_ack_timeout;
        match self.send_line(&gen, line, &send_stop) {
            Ok(true) => {}
            Ok(false) => {
                self.recycle(&gen);
                return Err(Refusal::new(
                    "backend_load_timeout",
                    format!(
                        "unload line for {model_id} not written within {:?} (child not reading stdin)",
                        self.load_ack_timeout
                    ),
                ));
            }
            Err(e) => {
                self.recycle(&gen);
                return Err(e);
            }
        }
        let ack = Ack {
            field: "unloaded", model_id, op_id: &op_id,
            artifact: None, started: budget_start,
        };
        self.wait_ack(&gen, ack, &|| false)?;
        *lock(&gen.loaded_model) = None;
        let mut stored = lock(&self.stored_load);
        if stored.as_ref().map(|(m, ..)| m.as_str()) == Some(model_id) {
            *stored = None;
        }
        Ok(())
    }
}

/// Persistent writer thread for one child generation: the only thread
/// that ever writes to the child's stdin, fed by a bounded channel.
/// A child that stops reading stdin blocks only this thread; callers
/// poll their deadline/cancellation and recycle (kill the process
/// group), which closes the pipe and ends this thread with EPIPE.
fn writer_loop(mut stdin: std::process::ChildStdin, rx: mpsc::Receiver<WriteMsg>) {
    while let Ok(msg) = rx.recv() {
        let result = writeln!(stdin, "{}", msg.line)
            .and_then(|_| stdin.flush())
            .map_err(|e| e.to_string());
        let failed = result.is_err();
        if let Some(ack) = msg.ack {
            let _ = ack.send(result);
        }
        if failed {
            return;
        }
    }
}

/// Persistent reader thread for one child generation: forwards stdout
/// lines (capped at 256 KiB) to a BOUNDED channel. When nobody is
/// consuming (adapter idle, child spewing), the channel fills, this
/// thread blocks, the pipe fills, and the child blocks writing —
/// adapter memory stays bounded instead of queueing output forever.
/// Ends on EOF; an oversized or non-UTF-8 line is reported once and
/// ends the thread (the generate side recycles the child on receipt).
fn reader_loop(stdout: std::process::ChildStdout, tx: mpsc::SyncSender<LineMsg>) {
    let mut reader = BufReader::new(stdout);
    let mut line: Vec<u8> = Vec::new();
    loop {
        line.clear();
        match read_line_capped(&mut reader, &mut line, MAX_EVENT_LINE_BYTES) {
            Ok(ReadOutcome::Line) => match String::from_utf8(line.clone()) {
                Ok(text) => {
                    if tx.send(LineMsg::Line(text)).is_err() {
                        return;
                    }
                }
                Err(_) => {
                    let _ = tx.send(LineMsg::Io("child stdout is not valid UTF-8".into()));
                    return;
                }
            },
            Ok(ReadOutcome::Eof) => {
                let _ = tx.send(LineMsg::Eof);
                return;
            }
            Ok(ReadOutcome::Oversized) => {
                let _ = tx.send(LineMsg::Oversized);
                return;
            }
            Err(e) => {
                let _ = tx.send(LineMsg::Io(e.to_string()));
                return;
            }
        }
    }
}

enum ReadOutcome {
    Line,
    Eof,
    Oversized,
}

/// Read one `\n`-terminated line (without the newline) into `out`,
/// refusing to buffer more than `cap` bytes. A final unterminated line
/// at EOF is still delivered as a line; the next call reports Eof.
fn read_line_capped(
    reader: &mut BufReader<std::process::ChildStdout>,
    out: &mut Vec<u8>,
    cap: usize,
) -> std::io::Result<ReadOutcome> {
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(if out.is_empty() {
                ReadOutcome::Eof
            } else {
                ReadOutcome::Line
            });
        }
        match available.iter().position(|b| *b == b'\n') {
            Some(pos) => {
                if out.len() + pos > cap {
                    return Ok(ReadOutcome::Oversized);
                }
                out.extend_from_slice(&available[..pos]);
                reader.consume(pos + 1);
                if out.last() == Some(&b'\r') {
                    out.pop();
                }
                return Ok(ReadOutcome::Line);
            }
            None => {
                if out.len() + available.len() > cap {
                    return Ok(ReadOutcome::Oversized);
                }
                out.extend_from_slice(available);
                let consumed = available.len();
                reader.consume(consumed);
            }
        }
    }
}

pub fn json_string(s: &str) -> String {
    json::serialize(&Value::String(s.to_string()))
}

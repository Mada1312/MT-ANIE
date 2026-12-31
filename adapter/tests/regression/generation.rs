use super::*;
use std::sync::Barrier;

pub(super) fn wait_state(a: &Adapter<MockBackend>, id: &str, expected: RequestState) {
    let start = Instant::now();
    while a.request_status(id) != expected {
        assert!(start.elapsed() < Duration::from_secs(3));
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn scripted(tokens: Vec<u32>, reason: &str) -> Adapter<ScriptedBackend> {
    let a = Adapter::new(ScriptedBackend {
        tokens,
        reason: reason.into(),
    });
    a.register_model("m", identity(b"x"), &artifact("race", b"x"), 0);
    a.load_model("m").unwrap();
    a
}

fn assert_cancel<B: Backend + 'static>(a: Adapter<B>, max: u32) {
    let mut events = Vec::new();
    let result = a
        .generate_stream(&request("last", max), &mut |e| {
            if !e.finished {
                assert!(a.cancel_request("last"));
            }
            events.push(e);
        })
        .unwrap();
    assert_eq!(result.finish_reason, "cancelled");
    assert_eq!(result.token_ids, [65]);
    assert_eq!(events.len(), 2);
    assert!(events[1].finished);
    assert_eq!(events[1].finish_reason, "cancelled");
    assert_eq!(a.request_status("last"), RequestState::Cancelled);
    assert!(!a.cancel_request("last"));
}

#[test]
fn accepted_cancel_on_last_token_wins() {
    assert_cancel(mock_adapter(vec![65]), 1)
}

#[test]
fn late_tokens_do_not_commit() {
    assert_cancel(scripted(vec![65, 66], "stop"), 4)
}

#[test]
fn accepted_cancel_preserves_tokens_on_failure() {
    assert_cancel(scripted(vec![65], "failed"), 4)
}

#[test]
fn deadline_inside_callback_stops_uncooperative_backend() {
    let a = scripted(vec![65, 66], "stop");
    let mut req = request("deadline", 4);
    req.deadline_unix_ms = now_ms() + 100;
    let response = a
        .generate_stream(&req, &mut |e| {
            if e.token_id == 65 {
                std::thread::sleep(Duration::from_millis(120));
            }
        })
        .unwrap();
    assert_eq!(response.token_ids, [65]);
    assert_eq!(response.finish_reason, "cancelled");
}

#[test]
fn violation_stops_forwarding_at_first_invalid_token() {
    let a = scripted(vec![BYTE_VOCAB, 65], "stop");
    let mut events = Vec::new();
    let error = a
        .generate_stream(&request("invalid", 4), &mut |e| events.push(e))
        .unwrap_err();
    assert_eq!(error.name, "backend_protocol_violation");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].finish_reason, "failed");
}

#[test]
fn validation_failure_closes_admitted_stream() {
    let a = mock_adapter(vec![65]);
    let mut events = Vec::new();
    let error = a
        .generate_stream(&request("empty", 0), &mut |e| events.push(e))
        .unwrap_err();
    assert_eq!(error.name, "invalid_max_new_tokens");
    assert_eq!(events.len(), 1);
    assert!(events[0].finished);
    assert_eq!(events[0].finish_reason, "failed");
}

#[test]
fn queued_model_cannot_be_replaced_under_same_id() {
    let a = Arc::new(mock_adapter(vec![65]));
    let (tx, rx) = std::sync::mpsc::channel();
    let active = a.clone();
    let first = std::thread::spawn(move || {
        active.generate_stream(&request("active", 1), &mut |e| {
            if !e.finished {
                rx.recv_timeout(Duration::from_secs(3)).unwrap();
            }
        })
    });
    wait_state(&a, "active", RequestState::Decode);
    let worker = a.clone();
    let queued = std::thread::spawn(move || worker.generate(&request("queued", 2)));
    wait_state(&a, "queued", RequestState::Queued);
    a.register_model("m", identity(b"y"), &artifact("new", b"y"), 0);
    let reload = a.clone();
    let loading = std::thread::spawn(move || reload.load_model("m"));
    std::thread::sleep(Duration::from_millis(80));
    tx.send(()).unwrap();
    first.join().unwrap().unwrap();
    loading.join().unwrap().unwrap();
    assert!(queued.join().unwrap().is_err());
    assert_eq!(a.backend().generate_calls(), 1);
}

struct Switching(Barrier, AtomicU64);
impl Backend for Switching {
    fn generate(
        &self,
        _: &GenerateRequest,
        _: &dyn Fn() -> bool,
        _: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal> {
        Ok("stop".into())
    }
    fn load(&self, id: &str, _: &std::path::Path, _: u64, _: &[u8; 32]) -> Result<(), Refusal> {
        if id == "b" {
            self.0.wait();
            self.0.wait();
        }
        Ok(())
    }
    fn cancel(&self, _: &str) {
        self.1.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn reserved_cancel_does_not_reach_backend() {
    let a = Adapter::new(Switching(Barrier::new(2), AtomicU64::new(0)));
    a.reserve_request("reserved").unwrap();
    assert!(a.cancel_request("reserved"));
    assert_eq!(a.backend().1.load(Ordering::SeqCst), 0);
    assert_eq!(
        a.generate(&request("reserved", 1)).unwrap().finish_reason,
        "cancelled"
    );
}

fn during_switch() -> (Arc<Adapter<Switching>>, String) {
    let a = Arc::new(Adapter::new(Switching(Barrier::new(2), AtomicU64::new(0))));
    for id in ["a", "b"] {
        a.register_model(id, identity(b"x"), &artifact("switch", b"x"), 0);
    }
    a.load_model("a").unwrap();
    let worker = a.clone();
    let task = std::thread::spawn(move || worker.load_model("b"));
    a.backend().0.wait();
    let mut req = request("during", 2);
    req.deadline_unix_ms = now_ms() + 60;
    let reason = a.generate(&req).unwrap().finish_reason;
    a.register_model("b", identity(b"y"), &artifact("change", b"y"), 0);
    a.backend().0.wait();
    assert_eq!(
        task.join().unwrap().unwrap_err().name,
        "model_changed_during_load"
    );
    (a, reason)
}

#[test]
fn generation_waits_for_transition_with_deadline() {
    assert_eq!(during_switch().1, "cancelled")
}

#[test]
fn superseded_load_does_not_leave_old_residency() {
    assert!(during_switch().0.generate(&request("after", 1)).is_err());
}

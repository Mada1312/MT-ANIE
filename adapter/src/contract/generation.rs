use super::*;
use std::cell::Cell;
use std::sync::{MutexGuard, TryLockError};
use std::time::Duration;

impl<B: Backend + 'static> Adapter<B> {
    pub(super) fn begin(&self, id: &str) -> Result<Arc<AtomicBool>, Refusal> {
        validate_request_id(id)?;
        let mut state = lock(&self.inner.state);
        if state.reserved.remove(id) {
            return Ok(state.cancel_flags[id].clone());
        }
        if state.states.contains_key(id) {
            return Err(Refusal::new("duplicate_request_id", id.into()));
        }
        let flag = Arc::new(AtomicBool::new(false));
        state.states.insert(id.into(), RequestState::Submitted);
        state.cancel_flags.insert(id.into(), flag.clone());
        Ok(flag)
    }

    fn wait_for_model(&self, stopped: &dyn Fn() -> bool) -> Option<MutexGuard<'_, ()>> {
        while !stopped() {
            match self.inner.load_lock.try_lock() {
                Ok(guard) => return Some(guard),
                Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(2)),
            }
        }
        None
    }

    pub(super) fn run_request(
        &self,
        request: &GenerateRequest,
        stopped: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal> {
        let (resolved, generation) = self.validate_request(request)?;
        self.set_state(&request.request_id, RequestState::Queued);
        let Some(_guard) = self.wait_for_model(stopped) else {
            return Ok("cancelled".into());
        };
        {
            let mut state = lock(&self.inner.state);
            if !state
                .models
                .get(&resolved)
                .is_some_and(|m| m.resident && m.generation == generation)
            {
                return Err(Refusal::new("model_not_resident", resolved));
            }
            state
                .states
                .insert(request.request_id.clone(), RequestState::Decode);
        }
        if stopped() {
            return Ok("cancelled".into());
        }
        if request.model_id == resolved {
            return self.decode(request, stopped, on_event);
        }
        let mut req = request.clone();
        req.model_id = resolved;
        self.decode(&req, stopped, on_event)
    }

    fn decode(
        &self,
        request: &GenerateRequest,
        stopped: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(GenerateEvent),
    ) -> Result<String, Refusal> {
        let mut count = 0;
        let violation = Cell::new(None);
        let halt = || stopped() || violation.get().is_some();
        let finish = self.inner.backend.generate(request, &halt, &mut |event| {
            if halt() {
                return;
            }
            if let Some(problem) = invalid_event(request, &event, count) {
                violation.set(Some(problem));
                return;
            }
            count += 1;
            on_event(event);
        });
        if let Some(problem) = violation.get() {
            return Err(Refusal::new("backend_protocol_violation", problem.into()));
        }
        checked_finish(finish?)
    }

    // Cancellation acceptance and terminal state commit share this lock.
    pub(super) fn commit_finish(
        &self,
        id: &str,
        stopped: &dyn Fn() -> bool,
        mut result: Result<String, Refusal>,
    ) -> Result<String, Refusal> {
        let mut state = lock(&self.inner.state);
        if stopped() {
            result = Ok("cancelled".into());
        }
        let terminal = match &result {
            Ok(r) if r == "cancelled" => RequestState::Cancelled,
            Ok(_) => RequestState::Completed,
            Err(_) => RequestState::Failed,
        };
        state.states.insert(id.into(), terminal);
        state.cancel_flags.remove(id);
        result
    }
}

fn invalid_event(
    req: &GenerateRequest,
    event: &GenerateEvent,
    count: usize,
) -> Option<&'static str> {
    if event.request_id != req.request_id {
        Some("backend event for wrong request_id")
    } else if event.finished {
        Some("backend sent finished event via token callback")
    } else if event.token_id >= BYTE_VOCAB {
        Some("backend token_id outside vocabulary")
    } else if count >= req.max_new_tokens as usize {
        Some("backend emitted more than max_new_tokens")
    } else {
        None
    }
}

fn checked_finish(reason: String) -> Result<String, Refusal> {
    match reason.as_str() {
        "stop" | "length" | "cancelled" => Ok(reason),
        "failed" => Err(Refusal::new(
            "backend_failed",
            "backend reported finish_reason=failed".into(),
        )),
        _ => Err(Refusal::new(
            "backend_protocol_violation",
            format!("unknown finish_reason {reason:?}"),
        )),
    }
}

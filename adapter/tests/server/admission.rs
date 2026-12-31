use super::*;

fn ready(delay: &str) -> Server {
    let data = b"x";
    let mut s = Server::spawn(&[
        "--backend",
        "mock",
        "--mock-tokens",
        "65,66",
        "--mock-delay-ms",
        delay,
    ]);
    s.call_ok("reg", "register", register_params(&artifact(data), data));
    s.call_ok(
        "load",
        "load",
        json::obj(vec![("model_id", Value::String("m".into()))]),
    );
    s
}

#[test]
fn full_queue_rejects_excess_without_starving_controls() {
    let mut s = ready("5000");
    s.send(
        Value::String("active".into()),
        "generate_stream",
        generate_params("active", 2),
    );
    assert!(s.recv().get("event").is_some());
    for i in 0..64 {
        let id = format!("q{i}");
        s.send(
            Value::String(id.clone()),
            "generate",
            generate_params(&id, 1),
        );
    }
    s.send_raw(r#"{"id":"health","method":"health"}"#);
    let mut refused = None;
    loop {
        let r = s.recv();
        if r.get("id").and_then(Value::as_str) == Some("health") {
            break;
        }
        if let Some(error) = r.get("error") {
            assert_eq!(
                error.get("name").and_then(Value::as_str),
                Some("server_busy")
            );
            refused = r.get("id").cloned();
        }
    }
    assert_eq!(refused, Some(Value::String("q63".into())));
    let params = json::obj(vec![("request_id", Value::String("q63".into()))]);
    let status = s.call_ok("st", "status", params);
    assert_eq!(
        status.get("state").and_then(Value::as_str),
        Some("outcome_unknown")
    );
    s.send_raw(r#"{"id":"c","method":"cancel","params":{"request_id":"active"}}"#);
    loop {
        let r = s.recv();
        if r.get("id").and_then(Value::as_str) == Some("c") {
            assert_eq!(
                r.get("result")
                    .unwrap()
                    .get("cancellation_accepted")
                    .and_then(Value::as_bool),
                Some(true)
            );
            break;
        }
    }
}

#[test]
fn invalid_utf8_rejects_only_its_own_line() {
    let mut s = Server::spawn(&["--backend", "mock"]);
    s.stdin
        .write_all(b"\xff\n{\"id\":\"ok\",\"method\":\"health\"}\n")
        .unwrap();
    let error = s.recv();
    assert_eq!(
        error
            .get("error")
            .unwrap()
            .get("name")
            .and_then(Value::as_str),
        Some("invalid_json")
    );
    assert_eq!(s.recv().get("id").and_then(Value::as_str), Some("ok"));
}

#[test]
fn sampling_limits_apply_before_f32_rounding() {
    let mut s = ready("0");
    for (id, sampling) in [
        ("one", r#""top_p":1.00000001"#),
        ("two", r#""temperature":10.00000001"#),
        ("three", r#""top_p":-1e-50"#),
    ] {
        s.send_raw(&format!(r#"{{"id":"{id}","method":"generate","params":{{"request_id":"{id}","max_new_tokens":1,"sampling":{{{sampling}}}}}}}"#));
        let response = s.recv();
        assert_eq!(
            response
                .get("error")
                .and_then(|e| e.get("name"))
                .and_then(Value::as_str),
            Some("invalid_sampling"),
            "{response}"
        );
    }
}

#[test]
fn buffered_cancel_wins_even_with_one_immediate_token() {
    let mut s = ready("0");
    for n in 0..100 {
        let pair = format!(
            "{{\"id\":\"g\",\"method\":\"generate\",\"params\":{{\"request_id\":\"{n}\",\"max_new_tokens\":1}}}}\n{{\"id\":\"c\",\"method\":\"cancel\",\"params\":{{\"request_id\":\"{n}\"}}}}\n"
        );
        s.stdin.write_all(pair.as_bytes()).unwrap();
        let cancel = s.recv();
        assert_eq!(cancel.get("id").and_then(Value::as_str), Some("c"));
        assert_eq!(
            cancel
                .get("result")
                .unwrap()
                .get("cancellation_accepted")
                .and_then(Value::as_bool),
            Some(true)
        );
        let generated = s.recv();
        assert_eq!(
            generated
                .get("result")
                .unwrap()
                .get("finish_reason")
                .and_then(Value::as_str),
            Some("cancelled")
        );
    }
}

#[test]
fn in_flight_input_bytes_are_bounded_below_worker_limit() {
    let mut s = ready("15000");
    s.send(
        Value::String("active".into()),
        "generate_stream",
        generate_params("active", 2),
    );
    assert!(s.recv().get("event").is_some());
    let padding = " ".repeat(4 * 1024 * 1024);
    for n in 0..8 {
        s.send_raw(&format!(r#"{{"id":"b{n}","method":"generate","params":{{"request_id":"b{n}","max_new_tokens":1}}}}{padding}"#));
    }
    s.send_raw(r#"{"id":"health","method":"health"}"#);
    let response = s.recv();
    assert_eq!(response.get("id").and_then(Value::as_str), Some("b7"));
    assert_eq!(
        response
            .get("error")
            .unwrap()
            .get("name")
            .and_then(Value::as_str),
        Some("server_busy")
    );
    assert_eq!(s.recv().get("id").and_then(Value::as_str), Some("health"));
}

#[test]
fn out_of_range_sampling_still_consumes_request_id() {
    let mut s = ready("0");
    s.send_raw(r#"{"id":"bad","method":"generate","params":{"request_id":"used","max_new_tokens":1,"sampling":{"top_p":1.00000001}}}"#);
    let r = s.recv();
    assert_eq!(
        r.get("error").unwrap().get("name").and_then(Value::as_str),
        Some("invalid_sampling")
    );
    let (retry, _) = s.call("retry", "generate", generate_params("used", 1));
    assert_eq!(
        retry
            .get("error")
            .and_then(|e| e.get("name"))
            .and_then(Value::as_str),
        Some("duplicate_request_id")
    );
}

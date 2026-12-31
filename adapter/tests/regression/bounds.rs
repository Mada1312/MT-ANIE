use super::*;

#[test]
fn same_size_reload_honors_cancel_during_hash() {
    let b = process_backend("bad_token", None);
    let path = artifact("hash", b"");
    let size = 128 * 1024 * 1024;
    std::fs::File::create(&path).unwrap().set_len(size).unwrap();
    b.load("m", &path, size, &[42; 32]).unwrap();
    let mut req = request("bad", 1);
    req.model_id = "m".into();
    assert!(b.generate(&req, &|| false, &mut |_| {}).is_err());
    req.request_id = "next".into();
    let start = Instant::now();
    let stop = || start.elapsed() >= Duration::from_millis(60);
    let result = b.generate(&req, &stop, &mut |_| {});
    assert!(
        start.elapsed() < Duration::from_millis(400),
        "took {:?}",
        start.elapsed()
    );
    assert_eq!(result.unwrap(), "cancelled");
}

#[test]
fn prompt_encoding_polls_before_send() {
    let b = process_backend("deaf", None);
    let path = artifact("huge", b"x");
    b.load("m", &path, 1, &sha256(b"x")).unwrap();
    let mut req = request("huge", 2);
    req.model_id = "m".into();
    req.prompt_token_ids = vec![100; 4_000_000];
    let started = Instant::now();
    let stop = || started.elapsed() >= Duration::from_millis(10);
    assert_eq!(b.generate(&req, &stop, &mut |_| {}).unwrap(), "cancelled");
    assert!(
        started.elapsed() < Duration::from_millis(200),
        "took {:?}",
        started.elapsed()
    );
}

#[test]
fn wide_child_object_duplicate_detection_is_prompt() {
    let mut line = String::from("{");
    for n in 0..22000 {
        line.push_str(&format!("\"k{n:05}\":0,"));
    }
    line.push_str("\"k00000\":1}");
    assert!(line.len() < 256 * 1024);
    let started = Instant::now();
    assert!(json::parse(&line).unwrap_err().contains("duplicate"));
    assert!(
        started.elapsed() < Duration::from_millis(300),
        "took {:?}",
        started.elapsed()
    );
}

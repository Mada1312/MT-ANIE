use super::*;
const CHILD: &str = r#"
import json,os,subprocess,sys
mode,state=sys.argv[1:]
def emit(obj):print(json.dumps(obj),flush=True)
previous={}
for line in sys.stdin:
    msg=json.loads(line)
    if 'op_id' in msg:
        op='loaded' if 'load_model' in msg else 'unloaded'
        ack={op:True,'model_id':'m','op_id':msg['op_id']}
        if mode=='missing':
            emit({op:True,'model_id':'m'})
            ack[op]=False
        if mode=='conflict':ack['error']='refused'
        if mode=='duplicate' and op in previous:
            emit(previous[op])
            ack[op]=False
        if mode=='path':ack['artifact_path']=msg['artifact_path']
        if mode=='wrong':ack['artifact_path']='wrong'
        previous[op]=ack
        emit(ack)
    elif 'request_id' in msg:
        rid=msg['request_id']
        event={'request_id':rid,'finished':True,'finish_reason':'stop'}
        if mode in ('cancelled','orphan'):
            proc=subprocess.Popen(['sleep','6'])
            with open(state,'w') as f:f.write(str(proc.pid))
            if mode=='orphan':os._exit(0)
            event['finish_reason']='cancelled'
        if mode=='mixed':emit({'request_id':rid,'loaded':True,'token_id':80})
        if mode=='reload' and rid=='bad':emit({'request_id':rid,'token_id':259})
        if mode in ('at-cap','over-cap'):
            print(json.dumps(event).ljust(262144+int(mode=='over-cap')),flush=True)
            continue
        emit(event)
"#;

fn child(mode: &str, timeout: Duration) -> (Adapter<ProcessBackend>, PathBuf) {
    let path = artifact(mode, b"x");
    let pid = path.with_extension("pid");
    let b = ProcessBackend::spawn("python3", &["-c", CHILD, mode, pid.to_str().unwrap()]).unwrap();
    let a = Adapter::new(b.with_load_ack_timeout(timeout));
    a.register_model("m", identity(b"x"), &path, 0);
    (a, pid)
}

fn loaded(mode: &str) -> (Adapter<ProcessBackend>, PathBuf) {
    let pair = child(mode, Duration::from_secs(3));
    pair.0.load_model("m").unwrap();
    pair
}

#[test]
fn success_ack_cannot_also_report_error() {
    let (a, _) = child("conflict", Duration::from_secs(2));
    assert_eq!(
        a.load_model("m").unwrap_err().name,
        "backend_protocol_violation"
    );
}
#[test]
fn artifact_echo_must_match_if_present() {
    loaded("path");
    let (a, _) = child("wrong", Duration::from_secs(2));
    assert_eq!(
        a.load_model("m").unwrap_err().name,
        "backend_protocol_violation"
    );
}
#[test]
fn uncorrelated_success_cannot_mask_refusal() {
    let (a, _) = child("missing", Duration::from_secs(2));
    assert_eq!(a.load_model("m").unwrap_err().name, "backend_load_failed");
}
#[test]
fn duplicate_load_cannot_mask_refusal() {
    let (a, _) = loaded("duplicate");
    assert_eq!(a.load_model("m").unwrap_err().name, "backend_load_failed");
    assert!(a.generate(&request("blocked", 2)).is_err());
}
#[test]
fn timeout_extremes_never_panic_or_bypass_expiry() {
    let (a, _) = child("ok", Duration::MAX);
    a.load_model("m").unwrap();
    let (b, _) = child("ok", Duration::ZERO);
    assert_eq!(b.load_model("m").unwrap_err().name, "backend_load_timeout");
}
#[test]
fn mixed_ack_and_token_is_a_protocol_violation() {
    let (a, _) = loaded("mixed");
    assert_eq!(
        a.generate(&request("mixed", 2)).unwrap_err().name,
        "backend_protocol_violation"
    );
}
#[test]
fn child_line_limit_is_inclusive() {
    let (a, _) = loaded("at-cap");
    assert_eq!(a.generate(&request("at", 2)).unwrap().finish_reason, "stop");
    let (b, _) = loaded("over-cap");
    assert_eq!(
        b.generate(&request("over", 2)).unwrap_err().name,
        "backend_protocol_violation"
    );
}

#[cfg(target_os = "linux")]
fn assert_gone(path: PathBuf) {
    let id = std::fs::read_to_string(path).unwrap();
    let proc = PathBuf::from(format!("/proc/{id}"));
    let start = Instant::now();
    while proc.exists() {
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "grandchild {id} still alive"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}
#[test]
#[cfg(target_os = "linux")]
fn child_reported_cancel_reaps_group() {
    let (a, pid) = loaded("cancelled");
    assert_eq!(
        a.generate(&request("gc", 2)).unwrap().finish_reason,
        "cancelled"
    );
    assert_gone(pid);
}
#[test]
#[cfg(target_os = "linux")]
fn leader_exit_with_grandchild_holding_pipes() {
    let (a, pid) = loaded("orphan");
    let mut req = request("orphan", 2);
    req.deadline_unix_ms = now_ms() + 1500;
    assert_eq!(a.generate(&req).unwrap_err().name, "backend_exited");
    assert_gone(pid);
}
#[test]
fn changed_size_is_rejected_before_hashing() {
    let (a, pid) = loaded("reload");
    assert!(a.generate(&request("bad", 1)).is_err());
    std::fs::File::create(pid.with_extension("gguf"))
        .unwrap()
        .set_len(128 * 1024 * 1024)
        .unwrap();
    let mut req = request("large", 2);
    req.deadline_unix_ms = now_ms() + 300;
    assert_eq!(a.generate(&req).unwrap_err().name, "artifact_size_mismatch");
}

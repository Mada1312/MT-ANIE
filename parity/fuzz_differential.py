"""Differential fuzz: Python core vs Rust core on random operation sequences
including vocalised Arabic, combining marks and control characters.
Rust side is driven through the `fuzzdrive` bin (JSON-lines ops on stdin,
canonical result lines on stdout). Deterministic seeds; exit 1 on divergence.
"""
import json, random, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "reference-python"))
from mt_anie.memory import Access, Evidence, Memory, Query, SearchPolicy

ROOT = Path(__file__).parent.parent
BIN = ROOT / "target" / "release" / "fuzzdrive"

WORDS = ["orchard", "limit", "مدة", "مُدَّةُ", "الِاحْتِفَاظِ", "سياسة", "shipping",
         "a_b", "x42", "د", "ة", "hello-world", "don't", "café", "naïve",
         "Ωμέγα", "привет", "日本語", "e\u0301clair", "a\u200db", "\x1csep",
         "tab\there", "under_score", "42", "3.14", "مُحَمَّد", "ٱلسَّلَامُ"]
KEYS = ["", "k1", "k2", "limit", "مفتاح"]

def gen_ops(rng, n=40):
    ops = []
    for i in range(n):
        kind = rng.random()
        if kind < 0.55:
            body = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 5)))
            ops.append({"op": "put", "id": f"e{rng.randint(0, 12)}",
                        "chat": rng.choice(["a", "b"]), "body": body,
                        "key": rng.choice(KEYS), "eff": rng.randint(0, 30),
                        "links": [rng.choice(["k1", "k2", "limit"])] if rng.random() < 0.25 else []})
        elif kind < 0.9:
            text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 3)))
            ops.append({"op": "search", "text": text,
                        "mode": rng.choice(["graph", "bm25", "temporal", "recent"]),
                        "budget": rng.choice([3, 10, 30, 320]),
                        "seeds": rng.choice([1, 3, 12]),
                        "hops": rng.choice([0, 1, 2]),
                        "at": rng.choice([5, 15, 10**9]),
                        "known": rng.choice([1, 5, 2**63 - 1]),
                        "required": [rng.choice(["k1", "limit"])] if rng.random() < 0.2 else []})
        else:
            ops.append({"op": "forget", "chat": rng.choice(["a", "b"])})
    return ops

def run_python(ops):
    out = []
    with tempfile.TemporaryDirectory() as d:
        m = Memory(Path(d) / "db")
        acl = Access("t", ("a", "b"), ("a", "b"))
        for op in ops:
            try:
                if op["op"] == "put":
                    seq = m.put(acl, Evidence(op["id"], op["chat"], op["body"],
                                               op["key"], op["eff"], tuple(op["links"])))
                    out.append(f"put seq={seq}")
                elif op["op"] == "search":
                    q = Query(op["text"], at=op["at"], known=op["known"],
                              required=tuple(op["required"]),
                              policy=SearchPolicy(op["mode"], op["budget"], op["seeds"], op["hops"]))
                    r = m.search(acl, q)
                    out.append(f"search ids={','.join(r.ids)} state={r.state} units={r.units}")
                else:
                    m.forget(acl, op["chat"]); out.append("forget ok")
            except Exception as e:
                out.append(f"error {type(e).__name__}: {e}")
        m.close()
    return out

def run_rust(ops):
    payload = "\n".join(json.dumps(op, ensure_ascii=False) for op in ops) + "\n"
    proc = subprocess.run([str(BIN)], input=payload, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"fuzzdrive failed: {proc.stderr}")
    return proc.stdout.strip().split("\n") if proc.stdout.strip() else []

def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    diverged = 0
    for seed in range(trials):
        ops = gen_ops(random.Random(seed))
        py, rs = run_python(ops), run_rust(ops)
        if py != rs:
            diverged += 1
            print(f"DIVERGENCE seed={seed}")
            for i, (a, b) in enumerate(zip(py, rs)):
                if a != b:
                    print(f"  op{i} {ops[i]}\n  py: {a}\n  rs: {b}")
                    break
            if diverged >= 5:
                break
    print(f"trials={trials} diverged={diverged}")
    return 1 if diverged else 0

if __name__ == "__main__":
    sys.exit(main())

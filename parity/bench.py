import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "reference-python"))
from mt_anie.memory import Access, Evidence, Memory, Query

with tempfile.TemporaryDirectory() as d:
    m = Memory(Path(d) / "db")
    acl = Access("alpha", ("a",), ("a",))
    t = time.perf_counter()
    for batch in range(10):
        m.put_batch(acl, tuple(
            Evidence(f"e{batch}-{i}", "a", f"orchard tree seed number {i} retention policy shipping")
            for i in range(2048)))
    put_s = time.perf_counter() - t
    t = time.perf_counter()
    total = sum(len(m.search(acl, Query("orchard retention")).ids) for _ in range(2000))
    print(f"put_20480_s={put_s:.3f} search_2000_s={time.perf_counter()-t:.3f} total_ids={total}")

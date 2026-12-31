"""Golden parity scenarios run against the qualified Python core.
Output is canonical lines; the Rust harness must produce identical lines."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "reference-python"))
from mt_anie.memory import Access, Evidence, Memory, Query, SearchPolicy
from mt_anie.grouped import GroupedMemory
from mt_anie.query_limits import LimitedMemory, QueryStopped

out = []
def show(label, result):
    out.append(f"{label}: ids={','.join(result.ids)} state={result.state} units={result.units}")
def err(label, fn):
    try:
        fn(); out.append(f"{label}: NO-ERROR")
    except Exception as e:
        out.append(f"{label}: {type(e).__name__}: {e}")

with tempfile.TemporaryDirectory() as d:
    m = Memory(Path(d) / "db")
    w = Access("alpha", ("a", "b"), ("a", "b")); r = Access("alpha", ("a", "b"))
    def add(id, chat, body, key="", eff=1, links=()):
        return m.put(w, Evidence(id, chat, body, key, eff, links))
    out.append(f"seq1={add('v1','a','old limit 42','limit')}")
    add('v2','a','new limit 88','limit',20)
    show("temporal-at10", m.search(r, Query("limit", at=10)))
    show("temporal-at30", m.search(r, Query("limit", at=30)))
    show("known-snapshot", m.search(r, Query("limit", known=1)))
    add('a1','a','shipping retention',links=('k1',))
    add('b1','b','مدة الاحتفاظ','k1',links=('k2',))
    add('b2','b','policy source','k2')
    q = Query("shipping retention", policy=SearchPolicy("graph",30,1,2))
    show("graph-2hop", m.search(r, q))
    show("graph-restricted", m.search(Access("alpha",("a",)), q))
    show("graph-hops0", m.search(r, Query("shipping", policy=SearchPolicy("graph",30,1,0))))
    show("bm25-mode", m.search(r, Query("limit", policy=SearchPolicy("bm25",320,12,2))))
    show("recent-mode", m.search(r, Query("anything", policy=SearchPolicy("recent",320,3,2))))
    show("temporal-mode", m.search(r, Query("limit", policy=SearchPolicy("temporal",320,12,2))))
    show("required-ok", m.search(r, Query("zzz", required=("limit",))))
    show("required-missing", m.search(r, Query("zzz", required=("nope",))))
    show("required-over-budget", m.search(r, Query("body", required=("limit",), policy=SearchPolicy("graph",1))))
    show("budget-tight", m.search(r, Query("limit", policy=SearchPolicy("graph",3))))
    show("empty-query", m.search(r, Query("")))
    show("punct-query", m.search(r, Query('limit" NEAR(*)')))
    show("arabic", m.search(r, Query("الاحتفاظ")))
    # disagreement
    add('a0','a','red mode','mode'); add('b0','b','blue mode','mode')
    show("disagreement", m.search(r, Query("mode", required=("mode",))))
    # tenant isolation
    m.put(Access("beta",(),("a",)), Evidence("same","a","public information"))
    add('same','a','sensitive phrase')
    show("tenant-beta-sensitive", m.search(Access("beta",("a",)), Query("sensitive")))
    show("tenant-beta-public", m.search(Access("beta",("a",)), Query("public")))
    err("write-denied", lambda: m.put(r, Evidence("new","a","not allowed")))
    err("forget-denied", lambda: m.forget(r, "a"))
    # idempotent + conflict + batch rollback
    out.append(f"idempotent={add('same','a','sensitive phrase')}")
    err("id-conflict", lambda: add('same','a','different'))
    err("batch-rollback", lambda: m.put_batch(w,(Evidence("bb","b","onlynew"),Evidence("same","a","different"))))
    show("rollback-search", m.search(r, Query("onlynew")))
    err("batch-empty", lambda: m.put_batch(w,()))
    err("batch-too-big", lambda: m.put_batch(w, tuple(Evidence(str(i),"a","x") for i in range(2049))))
    # validation boundaries
    err("ident-empty", lambda: Evidence("","a","body"))
    err("ident-long", lambda: Evidence("x"*129,"a","body"))
    err("ident-nul", lambda: Evidence("x\0y","a","body"))
    err("body-empty", lambda: Evidence("i","a",""))
    err("body-long", lambda: Evidence("i","a","x"*16385))
    out.append(f"body-max-ok={len(Evidence('i','a','x'*16384).body)}")
    err("links-many", lambda: Evidence("i","a","b",links=tuple(f"k{i}" for i in range(9))))
    err("policy-mode", lambda: SearchPolicy("nope"))
    err("policy-budget0", lambda: SearchPolicy("graph",0))
    err("policy-seeds65", lambda: SearchPolicy("graph",320,65))
    err("policy-hops9", lambda: SearchPolicy("graph",320,12,9))
    err("query-long", lambda: Query("x"*4097))
    err("required-many", lambda: Query("x", required=tuple(f"k{i}" for i in range(33))))
    err("access-many", lambda: Access("t", tuple(f"c{i}" for i in range(1025))))
    # cost / terms
    from mt_anie.types import Record
    for body in ["hello world", "hello, world!", "a_b c__d _e f_", "مدة الاحتفاظ 42", "x"*5, "one-two three.four"]:
        out.append(f"cost[{body}]={Record(1, Evidence('i','a',body)).cost}")
    # forget removes dependency
    m.forget(w, "b")
    show("after-forget-b", m.search(r, Query("shipping")))
    m.close()

with tempfile.TemporaryDirectory() as d:
    g = GroupedMemory(Path(d) / "db")
    acl = Access("tenant", ("a","b"), ("a","b"))
    first, second = Evidence("1","a","orchard"), Evidence("2","b","banana")
    err("grouped-rollback", lambda: g.put_batch(acl,(first,second,Evidence("1","a","altered"))))
    show("grouped-empty", g.search(acl, Query("orchard banana")))
    out.append(f"grouped-seqs={g.put_batch(acl,(first,second,first))}")
    show("grouped-search", g.search(acl, Query("orchard banana")))
    g.close()

with tempfile.TemporaryDirectory() as d:
    lm = LimitedMemory(Path(d) / "db")
    acl = Access("tenant", ("a",), ("a",))
    lm.put_batch(acl, tuple(Evidence(str(i),"a","orchard tree seed") for i in range(600)))
    checks = [0]
    def cancelled():
        # True only after >=10 predicate calls: pre+post checks alone (2 calls,
        # i.e. progress handler never installed) must NOT stop the search;
        # the in-scan progress handler supplies the rest (~28 calls here).
        checks[0] += 1
        return checks[0] >= 10
    try:
        lm.search(acl, Query("orchard"), cancelled=cancelled)
        out.append("limited: NO-ERROR")
    except QueryStopped:
        out.append("limited: QueryStopped")
    show("limited-reuse", lm.search(acl, Query("orchard")))
    lm.close()

# --- Mutation-hardening scenarios (Claude review 2026-12-30): each targets a
# defect class the original goldens missed. ---
with tempfile.TemporaryDirectory() as d:
    m = Memory(Path(d) / "db")
    w = Access("alpha", ("a", "b"), ("a", "b")); r = Access("alpha", ("a", "b"))
    def add(id, chat, body, key="", eff=1, links=()):
        return m.put(w, Evidence(id, chat, body, key, eff, links))
    # head tie-break: same key+effective, later seq wins
    add('t1','a','first tie','tie',5); add('t2','a','second tie','tie',5)
    show("tie-break", m.search(r, Query("zzz", required=("tie",))))
    # disagreement by links only: same body, different links across chats
    add('d1','a','same body','dl',1,('x1',)); add('d2','b','same body','dl',1,('x2',))
    add('x1r','a','dep one','x1'); add('x2r','b','dep two','x2')
    show("disagreement-links", m.search(r, Query("zzz", required=("dl",))))
    # hop limit exact: seed -> k1 (leaf). hops0 must fail, hops1 must pass.
    add('h0','a','hopseed token',links=('hk',)); add('h1','a','leaf body','hk')
    show("hop0-exact", m.search(r, Query("hopseed", policy=SearchPolicy("graph",30,1,0))))
    show("hop1-exact", m.search(r, Query("hopseed", policy=SearchPolicy("graph",30,1,1))))
    # known filter in lexical + recent: v2 invisible at known=seq(v1)
    s1 = add('kv1','a','knownword old','kk',1); s2 = add('kv2','a','knownword newonly','kk',2)
    show("known-lexical-before", m.search(r, Query("newonly", known=s1)))
    show("known-lexical-after", m.search(r, Query("newonly", known=s2)))
    show("known-recent", m.search(r, Query("x", known=s1, policy=SearchPolicy("recent",320,1,2))))
    # vocalised Arabic: harakat are not \w in CPython; cost + FTS splitting
    from mt_anie.types import Record
    out.append(f"cost-vocalised={Record(1, Evidence('i','a','مُدَّةُ الِاحْتِفَاظِ')).cost}")
    add('va','a','د')
    show("vocalised-query", m.search(r, Query("مُدَّة", policy=SearchPolicy("bm25",320,12,2))))
    add('vb','a','مُدَّةُ الِاحْتِفَاظِ')
    show("vocalised-doc", m.search(r, Query("الاحتفاظ", policy=SearchPolicy("bm25",320,12,2))))
    # forget drops FTS: recreate same chat, old term gone, new term found
    add('f1','b','forgetterm alpha')
    show("forget-before", m.search(r, Query("forgetterm", policy=SearchPolicy("bm25",320,12,2))))
    m.forget(w, "b")
    add('f2','b','newterm beta')
    show("forget-fts-old", m.search(r, Query("forgetterm", policy=SearchPolicy("bm25",320,12,2))))
    show("forget-fts-new", m.search(r, Query("newterm", policy=SearchPolicy("bm25",320,12,2))))
    m.close()

# graph record cap: chain of exactly 128 passes, 129 fails (all-or-nothing)
for total in (128, 129):
    with tempfile.TemporaryDirectory() as d:
        # Wide closure: seed links are capped at 8, so build a binary tree:
        # node i links c(2i+1), c(2i+2); depth <= 7 for 128 nodes.
        m = Memory(Path(d) / "db")
        acl = Access("t", ("a",), ("a",))
        entries = []
        for i in range(total):
            links = tuple(f"c{j}" for j in (2*i+1, 2*i+2) if j < total)
            body = "chainseed" if i == 0 else "node"
            entries.append(Evidence(f"n{i}", "a", body, f"c{i}", 1, links))
        m.put_batch(acl, tuple(entries))
        res = m.search(acl, Query("chainseed", policy=SearchPolicy("graph", 100000, 1, 8)))
        out.append(f"graph-cap-{total}: count={len(res.ids)} state={res.state} units={res.units}")
        m.close()

# secure_delete: forgotten secret must not remain in raw DB bytes
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "db"
    m = Memory(path)
    acl = Access("t", ("a",), ("a",))
    secret = "zqxjkvbsecretphrase"
    m.put(acl, Evidence("s1", "a", secret + " " + secret))
    m.forget(acl, "a")
    m.close()
    raw = path.read_bytes()
    out.append(f"secure-delete-bytes: secret_present={secret.encode() in raw}")

print("\n".join(out))

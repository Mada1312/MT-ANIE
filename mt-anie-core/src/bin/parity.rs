//! Same golden scenarios as parity/scenarios.py; output must be identical.
use mt_anie_core::*;
use std::cell::Cell;
use std::path::PathBuf;

fn show(out: &mut Vec<String>, label: &str, r: &SearchResult) {
    out.push(format!(
        "{label}: ids={} state={} units={}",
        r.ids().join(","),
        r.state(),
        r.units()
    ));
}
fn err(out: &mut Vec<String>, label: &str, r: Result<impl std::fmt::Debug>) {
    match r {
        Ok(_) => out.push(format!("{label}: NO-ERROR")),
        Err(Error::Value(m)) => out.push(format!("{label}: ValueError: {m}")),
        Err(Error::Type(m)) => out.push(format!("{label}: TypeError: {m}")),
        Err(Error::Permission(m)) => out.push(format!("{label}: PermissionError: {m}")),
        Err(Error::QueryStopped) => out.push(format!("{label}: QueryStopped")),
        Err(Error::Sqlite(m)) => out.push(format!("{label}: SqliteError: {m}")),
    }
}
fn ev(id: &str, chat: &str, body: &str) -> Evidence {
    Evidence::new(id, chat, body, "", 1, vec![]).unwrap()
}
fn evk(id: &str, chat: &str, body: &str, key: &str, eff: i64, links: Vec<&str>) -> Evidence {
    Evidence::new(
        id,
        chat,
        body,
        key,
        eff,
        links.iter().map(|s| s.to_string()).collect(),
    )
    .unwrap()
}
fn q(text: &str) -> Query {
    Query::new(text, i64::MAX / 2, i64::MAX, vec![], SearchPolicy::default()).unwrap()
}
fn tempdb(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mt-anie-parity-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("db")
}

fn main() {
    let mut out: Vec<String> = Vec::new();
    {
        let mut m = Memory::open(&tempdb("main")).unwrap();
        let w = Access::new("alpha", vec!["a".into(), "b".into()], vec!["a".into(), "b".into()]).unwrap();
        let r = Access::new("alpha", vec!["a".into(), "b".into()], vec![]).unwrap();
        let seq1 = m.put(&w, &evk("v1", "a", "old limit 42", "limit", 1, vec![])).unwrap();
        out.push(format!("seq1={seq1}"));
        m.put(&w, &evk("v2", "a", "new limit 88", "limit", 20, vec![])).unwrap();
        let at = |t: i64| Query::new("limit", t, i64::MAX, vec![], SearchPolicy::default()).unwrap();
        show(&mut out, "temporal-at10", &m.search(&r, &at(10)).unwrap());
        show(&mut out, "temporal-at30", &m.search(&r, &at(30)).unwrap());
        show(&mut out, "known-snapshot", &m.search(&r, &Query::new("limit", i64::MAX / 2, 1, vec![], SearchPolicy::default()).unwrap()).unwrap());
        m.put(&w, &evk("a1", "a", "shipping retention", "", 1, vec!["k1"])).unwrap();
        m.put(&w, &evk("b1", "b", "مدة الاحتفاظ", "k1", 1, vec!["k2"])).unwrap();
        m.put(&w, &evk("b2", "b", "policy source", "k2", 1, vec![])).unwrap();
        let graph = Query::new("shipping retention", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::new(Mode::Graph, 30, 1, 2).unwrap()).unwrap();
        show(&mut out, "graph-2hop", &m.search(&r, &graph).unwrap());
        let restricted = Access::new("alpha", vec!["a".into()], vec![]).unwrap();
        show(&mut out, "graph-restricted", &m.search(&restricted, &graph).unwrap());
        let hops0 = Query::new("shipping", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::new(Mode::Graph, 30, 1, 0).unwrap()).unwrap();
        show(&mut out, "graph-hops0", &m.search(&r, &hops0).unwrap());
        for (label, mode, text) in [
            ("bm25-mode", Mode::Bm25, "limit"),
            ("recent-mode", Mode::Recent, "anything"),
            ("temporal-mode", Mode::Temporal, "limit"),
        ] {
            let seeds = if label == "recent-mode" { 3 } else { 12 };
            let query = Query::new(text, i64::MAX / 2, i64::MAX, vec![], SearchPolicy::new(mode, 320, seeds, 2).unwrap()).unwrap();
            show(&mut out, label, &m.search(&r, &query).unwrap());
        }
        let req = |keys: Vec<&str>, budget: i64| {
            Query::new("zzz", i64::MAX / 2, i64::MAX, keys.iter().map(|s| s.to_string()).collect(), SearchPolicy::new(Mode::Graph, budget, 12, 2).unwrap()).unwrap()
        };
        show(&mut out, "required-ok", &m.search(&r, &req(vec!["limit"], 320)).unwrap());
        show(&mut out, "required-missing", &m.search(&r, &req(vec!["nope"], 320)).unwrap());
        show(&mut out, "required-over-budget", &m.search(&r, &Query::new("body", i64::MAX / 2, i64::MAX, vec!["limit".into()], SearchPolicy::new(Mode::Graph, 1, 12, 2).unwrap()).unwrap()).unwrap());
        show(&mut out, "budget-tight", &m.search(&r, &Query::new("limit", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::new(Mode::Graph, 3, 12, 2).unwrap()).unwrap()).unwrap());
        show(&mut out, "empty-query", &m.search(&r, &q("")).unwrap());
        show(&mut out, "punct-query", &m.search(&r, &q("limit\" NEAR(*)")).unwrap());
        show(&mut out, "arabic", &m.search(&r, &q("الاحتفاظ")).unwrap());
        m.put(&w, &evk("a0", "a", "red mode", "mode", 1, vec![])).unwrap();
        m.put(&w, &evk("b0", "b", "blue mode", "mode", 1, vec![])).unwrap();
        show(&mut out, "disagreement", &m.search(&r, &Query::new("mode", i64::MAX / 2, i64::MAX, vec!["mode".into()], SearchPolicy::default()).unwrap()).unwrap());
        let beta_w = Access::new("beta", vec![], vec!["a".into()]).unwrap();
        m.put(&beta_w, &ev("same", "a", "public information")).unwrap();
        let same_seq = m.put(&w, &ev("same", "a", "sensitive phrase")).unwrap();
        let beta_r = Access::new("beta", vec!["a".into()], vec![]).unwrap();
        show(&mut out, "tenant-beta-sensitive", &m.search(&beta_r, &q("sensitive")).unwrap());
        show(&mut out, "tenant-beta-public", &m.search(&beta_r, &q("public")).unwrap());
        err(&mut out, "write-denied", m.put(&r, &ev("new", "a", "not allowed")));
        err(&mut out, "forget-denied", m.forget(&r, "a"));
        let idem = m.put(&w, &ev("same", "a", "sensitive phrase")).unwrap();
        assert_eq!(idem, same_seq);
        out.push(format!("idempotent={idem}"));
        err(&mut out, "id-conflict", m.put(&w, &ev("same", "a", "different")));
        err(&mut out, "batch-rollback", m.put_batch(&w, &[ev("bb", "b", "onlynew"), ev("same", "a", "different")]));
        show(&mut out, "rollback-search", &m.search(&r, &q("onlynew")).unwrap());
        err(&mut out, "batch-empty", m.put_batch(&w, &[]));
        let big: Vec<Evidence> = (0..2049).map(|i| ev(&i.to_string(), "a", "x")).collect();
        err(&mut out, "batch-too-big", m.put_batch(&w, &big));
        err(&mut out, "ident-empty", Evidence::new("", "a", "body", "", 1, vec![]));
        err(&mut out, "ident-long", Evidence::new(&"x".repeat(129), "a", "body", "", 1, vec![]));
        err(&mut out, "ident-nul", Evidence::new("x\0y", "a", "body", "", 1, vec![]));
        err(&mut out, "body-empty", Evidence::new("i", "a", "", "", 1, vec![]));
        err(&mut out, "body-long", Evidence::new("i", "a", &"x".repeat(16385), "", 1, vec![]));
        out.push(format!("body-max-ok={}", Evidence::new("i", "a", &"x".repeat(16384), "", 1, vec![]).unwrap().body().chars().count()));
        err(&mut out, "links-many", Evidence::new("i", "a", "b", "", 1, (0..9).map(|i| format!("k{i}")).collect()));
        err(&mut out, "policy-mode", Mode::parse("nope"));
        err(&mut out, "policy-budget0", SearchPolicy::new(Mode::Graph, 0, 12, 2));
        err(&mut out, "policy-seeds65", SearchPolicy::new(Mode::Graph, 320, 65, 2));
        err(&mut out, "policy-hops9", SearchPolicy::new(Mode::Graph, 320, 12, 9));
        err(&mut out, "query-long", Query::new(&"x".repeat(4097), 0, i64::MAX, vec![], SearchPolicy::default()));
        err(&mut out, "required-many", Query::new("x", 0, i64::MAX, (0..33).map(|i| format!("k{i}")).collect(), SearchPolicy::default()));
        err(&mut out, "access-many", Access::new("t", (0..1025).map(|i| format!("c{i}")).collect(), vec![]));
        for body in ["hello world", "hello, world!", "a_b c__d _e f_", "مدة الاحتفاظ 42", "xxxxx", "one-two three.four"] {
            let cost = ev("i", "a", body).cost();
            out.push(format!("cost[{body}]={cost}"));
        }
        m.forget(&w, "b").unwrap();
        show(&mut out, "after-forget-b", &m.search(&r, &q("shipping")).unwrap());
    }
    {
        let mut g = GroupedMemory::open(&tempdb("grouped")).unwrap();
        let acl = Access::new("tenant", vec!["a".into(), "b".into()], vec!["a".into(), "b".into()]).unwrap();
        let first = ev("1", "a", "orchard");
        let second = ev("2", "b", "banana");
        err(&mut out, "grouped-rollback", g.put_batch(&acl, &[first.clone(), second.clone(), ev("1", "a", "altered")]));
        show(&mut out, "grouped-empty", &g.search(&acl, &q("orchard banana")).unwrap());
        let seqs = g.put_batch(&acl, &[first, second, ev("1", "a", "orchard")]).unwrap();
        out.push(format!("grouped-seqs=({}, {}, {})", seqs[0], seqs[1], seqs[2]));
        show(&mut out, "grouped-search", &g.search(&acl, &q("orchard banana")).unwrap());
    }
    {
        let mut m = Memory::open(&tempdb("limited")).unwrap();
        let acl = Access::new("tenant", vec!["a".into()], vec!["a".into()]).unwrap();
        let entries: Vec<Evidence> = (0..600).map(|i| ev(&i.to_string(), "a", "orchard tree seed")).collect();
        m.put_batch(&acl, &entries).unwrap();
        let checks = Cell::new(0);
        let cancelled = || {
            checks.set(checks.get() + 1);
            checks.get() >= 10
        };
        match m.search_limited(&acl, &q("orchard"), None, Some(&cancelled)) {
            Err(Error::QueryStopped) => out.push("limited: QueryStopped".into()),
            other => out.push(format!("limited: {other:?}")),
        }
        show(&mut out, "limited-reuse", &m.search(&acl, &q("orchard")).unwrap());
    }

    // --- Mutation-hardening scenarios (mirror parity/scenarios.py) ---
    {
        let mut m = Memory::open(&tempdb("hardening")).unwrap();
        let w = Access::new("alpha", vec!["a".into(), "b".into()], vec!["a".into(), "b".into()]).unwrap();
        let r = Access::new("alpha", vec!["a".into(), "b".into()], vec![]).unwrap();
        let bm25 = |text: &str| Query::new(text, i64::MAX / 2, i64::MAX, vec![], SearchPolicy::new(Mode::Bm25, 320, 12, 2).unwrap()).unwrap();
        m.put(&w, &evk("t1", "a", "first tie", "tie", 5, vec![])).unwrap();
        m.put(&w, &evk("t2", "a", "second tie", "tie", 5, vec![])).unwrap();
        let req = |keys: Vec<&str>| Query::new("zzz", i64::MAX / 2, i64::MAX, keys.iter().map(|s| s.to_string()).collect(), SearchPolicy::default()).unwrap();
        show(&mut out, "tie-break", &m.search(&r, &req(vec!["tie"])).unwrap());
        m.put(&w, &evk("d1", "a", "same body", "dl", 1, vec!["x1"])).unwrap();
        m.put(&w, &evk("d2", "b", "same body", "dl", 1, vec!["x2"])).unwrap();
        m.put(&w, &evk("x1r", "a", "dep one", "x1", 1, vec![])).unwrap();
        m.put(&w, &evk("x2r", "b", "dep two", "x2", 1, vec![])).unwrap();
        show(&mut out, "disagreement-links", &m.search(&r, &req(vec!["dl"])).unwrap());
        m.put(&w, &evk("h0", "a", "hopseed token", "", 1, vec!["hk"])).unwrap();
        m.put(&w, &evk("h1", "a", "leaf body", "hk", 1, vec![])).unwrap();
        for (label, hops) in [("hop0-exact", 0), ("hop1-exact", 1)] {
            let query = Query::new("hopseed", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::new(Mode::Graph, 30, 1, hops).unwrap()).unwrap();
            show(&mut out, label, &m.search(&r, &query).unwrap());
        }
        let s1 = m.put(&w, &evk("kv1", "a", "knownword old", "kk", 1, vec![])).unwrap();
        let s2 = m.put(&w, &evk("kv2", "a", "knownword newonly", "kk", 2, vec![])).unwrap();
        for (label, known) in [("known-lexical-before", s1), ("known-lexical-after", s2)] {
            let query = Query::new("newonly", i64::MAX / 2, known, vec![], SearchPolicy::default()).unwrap();
            show(&mut out, label, &m.search(&r, &query).unwrap());
        }
        let query = Query::new("x", i64::MAX / 2, s1, vec![], SearchPolicy::new(Mode::Recent, 320, 1, 2).unwrap()).unwrap();
        show(&mut out, "known-recent", &m.search(&r, &query).unwrap());
        out.push(format!("cost-vocalised={}", ev("i", "a", "مُدَّةُ الِاحْتِفَاظِ").cost()));
        m.put(&w, &ev("va", "a", "د")).unwrap();
        show(&mut out, "vocalised-query", &m.search(&r, &bm25("مُدَّة")).unwrap());
        m.put(&w, &ev("vb", "a", "مُدَّةُ الِاحْتِفَاظِ")).unwrap();
        show(&mut out, "vocalised-doc", &m.search(&r, &bm25("الاحتفاظ")).unwrap());
        m.put(&w, &ev("f1", "b", "forgetterm alpha")).unwrap();
        show(&mut out, "forget-before", &m.search(&r, &bm25("forgetterm")).unwrap());
        m.forget(&w, "b").unwrap();
        m.put(&w, &ev("f2", "b", "newterm beta")).unwrap();
        show(&mut out, "forget-fts-old", &m.search(&r, &bm25("forgetterm")).unwrap());
        show(&mut out, "forget-fts-new", &m.search(&r, &bm25("newterm")).unwrap());
    }
    for total in [128usize, 129] {
        let mut m = Memory::open(&tempdb(&format!("cap{total}"))).unwrap();
        let acl = Access::new("t", vec!["a".into()], vec!["a".into()]).unwrap();
        let entries: Vec<Evidence> = (0..total)
            .map(|i| {
                let links: Vec<String> = [2 * i + 1, 2 * i + 2]
                    .into_iter()
                    .filter(|j| *j < total)
                    .map(|j| format!("c{j}"))
                    .collect();
                let body = if i == 0 { "chainseed" } else { "node" };
                Evidence::new(&format!("n{i}"), "a", body, &format!("c{i}"), 1, links).unwrap()
            })
            .collect();
        m.put_batch(&acl, &entries).unwrap();
        let query = Query::new("chainseed", i64::MAX / 2, i64::MAX, vec![], SearchPolicy::new(Mode::Graph, 100000, 1, 8).unwrap()).unwrap();
        let res = m.search(&acl, &query).unwrap();
        out.push(format!("graph-cap-{total}: count={} state={} units={}", res.ids().len(), res.state(), res.units()));
    }
    {
        let path = tempdb("secure");
        let secret = "zqxjkvbsecretphrase";
        {
            let mut m = Memory::open(&path).unwrap();
            let acl = Access::new("t", vec!["a".into()], vec!["a".into()]).unwrap();
            m.put(&acl, &ev("s1", "a", &format!("{secret} {secret}"))).unwrap();
            m.forget(&acl, "a").unwrap();
        }
        let raw = std::fs::read(&path).unwrap();
        let present = raw.windows(secret.len()).any(|w| w == secret.as_bytes());
        out.push(format!("secure-delete-bytes: secret_present={}", if present { "True" } else { "False" }));
    }
    println!("{}", out.join("\n"));
}

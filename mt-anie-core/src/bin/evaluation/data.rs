//! Each row is a bilingual scenario with independently specified gold paths.
//! Columns 1..6 hold evidence templates. Columns 7..12 hold the questions.
use mt_anie_core::Evidence;

pub struct Case {
    pub lang: &'static str,
    pub kind: &'static str,
    pub at: i64,
    pub known: i64,
    pub text: String,
    pub gold: Vec<String>,
    pub declared: bool,
}

impl Case {
    pub fn label(&self) -> String {
        format!("{}\t{}\t{}\t{}\t{}\t{}", self.lang, self.kind,
            self.at, self.known, self.text, self.gold.join(","))
    }
}

pub fn corpus() -> (Vec<Evidence>, Vec<Case>) {
    let templates: Vec<Vec<_>> = include_str!("scenarios.tsv").lines()
        .map(|row| row.split('\t').collect()).collect();
    let mut docs = Vec::new();
    let mut cases = Vec::new();
    for (i, pair) in include_str!("subjects.tsv").lines().enumerate() {
        for (lang, name) in pair.split('\t').enumerate() {
            let t = &templates[2 * (i % 4) + lang];
            let stem = format!("{}{:02}", t[0], i);
            let id = |suffix: &str| format!("{stem}-{suffix}");
            let middle = id("m");
            let end = id("z");
            let value = if i % 4 == 0 { 10 + i / 4 } else { 10 + i };
            let fill = |s: &str| s.replace("{}", name).replace('#', &middle)
                .replace('%', &end).replace('!', &value.to_string());
            // One third include declared dependencies. The rest only name keys.
            let declared = i % 3 == 0;
            let links = |key: &str| if declared { vec![key.to_owned()] } else { vec![] };
            let cutoff = docs.len() as i64 + 4;
            let decision = id("decision");
            for (suffix, column, key, effective, deps) in [
                ("end", 5, end.as_str(), 1, vec![]),
                ("mid", 4, middle.as_str(), 2, links(&end)),
                ("start", 3, "", 3, links(&middle)),
                ("old", 1, decision.as_str(), 10, vec![]),
                ("new", 2, decision.as_str(), 20, vec![]),
                ("noise", 6, "", 3, vec![]),
            ] {
                docs.push(Evidence::new(&id(suffix), "desk", &fill(t[column]), key, effective, deps).unwrap());
            }
            let now = i64::MAX;
            for (kind, column, at, known, gold) in [
                ("current", 7, 30, now, vec![id("new")]),
                ("historical", 8, 15, now, vec![id("old")]),
                ("known", 9, 30, cutoff, vec![id("old")]),
                ("direct", 10, 30, now, vec![id("start")]),
                ("bridge", 11, 30, now, vec![id("start"), id("mid")]),
                ("multi", 12, 30, now, vec![id("start"), id("mid"), id("end")]),
            ] {
                cases.push(Case { lang: t[0], kind, at, known, text: fill(t[column]), gold, declared });
            }
        }
    }
    (docs, cases)
}

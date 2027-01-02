//! Validate the published labels independently of the search implementation.
use std::collections::{BTreeMap, HashSet};
use std::process::Command;

#[test]
fn labels_cover_both_languages_versions_and_complete_paths() {
    let binary = option_env!("CARGO_BIN_EXE_anie_eval").expect("evaluation binary");
    let output = Command::new(binary).arg("--labels").output().unwrap();
    assert!(output.status.success());
    let labels = String::from_utf8(output.stdout).unwrap();
    let mut seen = HashSet::new();
    let mut counts = BTreeMap::new();
    for row in labels.lines() {
        let cols: Vec<_> = row.split('\t').collect();
        assert_eq!(cols.len(), 6);
        let (lang, kind, text, gold) = (cols[0], cols[1], cols[4], cols[5]);
        assert!(seen.insert(text), "duplicate query {text}");
        assert_eq!(lang == "ar", text.chars().any(|c| ('\u{0621}'..='\u{064a}').contains(&c)));
        let ids: Vec<_> = gold.split(',').collect();
        match kind {
            "current" => assert!(gold.ends_with("-new")),
            "historical" | "known" => assert!(gold.ends_with("-old")),
            "direct" => assert!(gold.ends_with("-start")),
            "bridge" => assert_eq!(ids.len(), 2),
            "multi" => assert_eq!(ids.len(), 3),
            _ => panic!("missing category"),
        }
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), ids.len());
        *counts.entry((lang, kind)).or_insert(0) += 1;
    }
    for lang in ["ar", "en"] {
        for kind in ["current", "historical", "known", "direct", "bridge", "multi"] {
            assert_eq!(counts.get(&(lang, kind)), Some(&48));
        }
    }
}

//! Attention-inspired retrieval ranking (opt-in `Mode::Attention`).
//!
//! The query plays the role of Q, each memory's key/id/chat/links are
//! its K, and the stored body is its V. A deterministic, explainable
//! relevance score ranks whole records; bodies are never blended,
//! rewritten, or merged, and provenance (id, chat, key, links,
//! effective time) is returned exactly as stored. There is no
//! language model and no external crate involved: normalization,
//! a small declared synonym table, character-trigram similarity,
//! recency, and supersession are all computed locally.
//!
//! The normalized `weight` is a softmax over the returned records,
//! provided only as an explanation of relative attention. Ordering
//! is by `total` score with a deterministic tie-break.

use crate::types::{Query, Record};
use std::collections::{HashMap, HashSet};

/// Explainable score for one returned record in `Mode::Attention`.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionScore {
    seq: i64,
    total: f64,
    weight: f64,
    lexical: f64,
    key_match: f64,
    phrase: f64,
    recency: f64,
    superseded_penalty: f64,
    activation: f64,
    matched_terms: Vec<String>,
}

impl AttentionScore {
    pub fn seq(&self) -> i64 {
        self.seq
    }
    pub fn total(&self) -> f64 {
        self.total
    }
    /// Softmax weight across the returned records (sums to 1 when
    /// any record is returned in attention mode; 0 otherwise).
    pub fn weight(&self) -> f64 {
        self.weight
    }
    pub fn lexical(&self) -> f64 {
        self.lexical
    }
    pub fn key_match(&self) -> f64 {
        self.key_match
    }
    pub fn phrase(&self) -> f64 {
        self.phrase
    }
    pub fn recency(&self) -> f64 {
        self.recency
    }
    pub fn superseded_penalty(&self) -> f64 {
        self.superseded_penalty
    }
    /// Spreading-activation contribution from linked memories
    /// (0 unless the policy mode is `Mode::Spreading`).
    pub fn activation(&self) -> f64 {
        self.activation
    }
    pub(crate) fn add_activation(&mut self, amount: f64) {
        self.activation += amount;
        self.total += amount;
    }
    pub fn matched_terms(&self) -> &[String] {
        &self.matched_terms
    }
}

/// Declared synonym groups (normalized forms). Matching through a
/// synonym counts less than an exact match. This table is part of
/// the deterministic contract: extending it changes ranking and
/// must be covered by tests.
const SYNONYMS: &[&[&str]] = &[
    &["سياره", "عربيه", "car", "vehicle"],
    &["شراء", "اشتري", "buy", "purchase"],
    &["قهوه", "بن", "coffee"],
    &["هاتف", "موبايل", "جوال", "phone", "mobile"],
    &["اجتماع", "لقاء", "meeting"],
    &["فاتوره", "invoice", "bill"],
    &["مخزن", "مستودع", "warehouse", "store"],
    &["سعر", "ثمن", "price", "cost"],
    &["عميل", "زبون", "customer", "client"],
    &["تسليم", "توصيل", "delivery", "shipping"],
    &["دفع", "سداد", "payment", "pay"],
    &["موظف", "عامل", "employee", "worker"],
];

fn synonyms_of(term: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    for group in SYNONYMS {
        if group.contains(&term) {
            for other in *group {
                if *other != term {
                    out.push(*other);
                }
            }
        }
    }
    out
}

/// Normalize one character for matching: Arabic hamza/ya/ta-marbuta
/// folding, harakat and tatweel removal, ASCII lowercasing.
fn normalize_char(c: char) -> Option<char> {
    match c {
        '\u{064b}'..='\u{0652}' | '\u{0670}' | '\u{0640}' => None,
        'أ' | 'إ' | 'آ' | 'ٱ' => Some('ا'),
        'ة' => Some('ه'),
        'ى' | 'ئ' => Some('ي'),
        'ؤ' => Some('و'),
        _ => Some(c.to_ascii_lowercase()),
    }
}

/// Light English suffix stemming (ASCII words only).
fn stem(term: &str) -> String {
    if !term.is_ascii() || term.len() < 4 {
        return term.to_string();
    }
    let t = term;
    if let Some(base) = t.strip_suffix("ies") {
        if base.len() >= 2 {
            return format!("{base}y");
        }
    }
    if t.ends_with("sses") || t.ends_with("xes") || t.ends_with("zes")
        || t.ends_with("ches") || t.ends_with("shes")
    {
        if let Some(base) = t.strip_suffix("es") {
            if base.len() >= 3 {
                return base.to_string();
            }
        }
    }
    for suffix in ["ing", "ed", "s"] {
        if let Some(base) = t.strip_suffix(suffix) {
            if base.len() >= 3 && !base.ends_with('s') {
                return base.to_string();
            }
        }
    }
    t.to_string()
}

/// Normalized matching terms of a text, in first-seen order.
pub(crate) fn terms(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let flush = |current: &mut String, out: &mut Vec<String>| {
        if current.chars().count() >= 2 {
            // Arabic definite article: السيارة and سيارة match.
            let bare = if current.chars().count() > 4 {
                current.strip_prefix("ال").unwrap_or(current.as_str())
            } else {
                current.as_str()
            };
            let term = stem(bare);
            if !out.contains(&term) {
                out.push(term);
            }
        }
        current.clear();
    };
    for c in text.chars() {
        match normalize_char(c) {
            Some(n) if n.is_alphanumeric() => current.push(n),
            Some(_) => flush(&mut current, &mut out),
            None => {}
        }
    }
    flush(&mut current, &mut out);
    out
}

fn trigrams(term: &str) -> HashSet<String> {
    let chars: Vec<char> = term.chars().collect();
    let mut out = HashSet::new();
    if chars.len() < 3 {
        out.insert(term.to_string());
        return out;
    }
    for w in chars.windows(3) {
        out.insert(w.iter().collect());
    }
    out
}

#[cfg(test)]
fn trigram_dice(a: &str, b: &str) -> f64 {
    dice_sets(&trigrams(a), &trigrams(b))
}

fn dice_sets(ta: &HashSet<String>, tb: &HashSet<String>) -> f64 {
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let shared = ta.intersection(tb).count() as f64;
    2.0 * shared / (ta.len() + tb.len()) as f64
}

/// Score every record in `pool` against the query. Returns scores
/// aligned with `pool` order; sorting is the caller's job.
pub(crate) fn score_pool(query: &Query, pool: &[Record]) -> Vec<AttentionScore> {
    let q_terms = terms(query.text());
    let n = pool.len().max(1) as f64;

    // Document frequency over the candidate pool for IDF weighting.
    let body_terms: Vec<Vec<String>> = pool
        .iter()
        .map(|r| terms(r.evidence().body()))
        .collect();
    // Trigram sets computed once per pool, not per comparison.
    let body_trigrams: Vec<Vec<HashSet<String>>> = body_terms
        .iter()
        .map(|doc| doc.iter().map(|t| trigrams(t)).collect())
        .collect();
    let query_trigrams: Vec<HashSet<String>> =
        q_terms.iter().map(|t| trigrams(t)).collect();
    let mut df: HashMap<&str, usize> = HashMap::new();
    for doc in &body_terms {
        for term in doc {
            *df.entry(term.as_str()).or_default() += 1;
        }
    }
    let idf = |term: &str| -> f64 {
        let d = *df.get(term).unwrap_or(&0) as f64;
        ((n + 1.0) / (d + 1.0)).ln() + 0.25
    };

    // Newest effective time per non-empty key, for supersession.
    let mut newest: HashMap<&str, (i64, i64)> = HashMap::new();
    for r in pool {
        let key = r.evidence().key();
        if !key.is_empty() {
            let entry = newest.entry(key).or_insert((i64::MIN, i64::MIN));
            *entry = (*entry).max((r.evidence().effective(), r.seq()));
        }
    }

    pool.iter()
        .enumerate()
        .map(|(i, record)| {
            let ev = record.evidence();
            let doc = &body_terms[i];
            let doc_set: HashSet<&str> = doc.iter().map(String::as_str).collect();
            let mut key_terms: Vec<String> = Vec::new();
            for field in [ev.key(), ev.id(), ev.chat()] {
                key_terms.extend(terms(field));
            }
            for link in ev.links() {
                key_terms.extend(terms(link));
            }

            let mut lexical = 0.0;
            let mut key_match = 0.0;
            let mut matched: Vec<String> = Vec::new();
            for (qi, qt) in q_terms.iter().enumerate() {
                if doc_set.contains(qt.as_str()) {
                    lexical += idf(qt);
                    matched.push(qt.clone());
                } else if synonyms_of(qt)
                    .iter()
                    .any(|s| doc_set.contains(s))
                {
                    lexical += 0.7 * idf(qt);
                    matched.push(qt.clone());
                } else {
                    // Morphology / typo tolerance via trigrams.
                    let best = body_trigrams[i]
                        .iter()
                        .map(|d| dice_sets(&query_trigrams[qi], d))
                        .fold(0.0_f64, f64::max);
                    if best >= 0.55 {
                        lexical += 0.6 * best * idf(qt);
                        matched.push(qt.clone());
                    }
                }
                if key_terms.iter().any(|k| k == qt) {
                    key_match += 2.5;
                    if !matched.contains(qt) {
                        matched.push(qt.clone());
                    }
                }
            }

            // Contiguous phrase bonus on normalized body terms.
            let mut phrase = 0.0;
            if q_terms.len() >= 2
                && doc
                    .windows(q_terms.len())
                    .any(|w| w == q_terms.as_slice())
            {
                phrase = 1.5;
            }

            // Bounded recency: at most 0.35, decaying over ~180 days.
            let age_days = (query.at().saturating_sub(ev.effective())).max(0) as f64 / 86_400.0;
            let recency = if query.at() > i64::MAX / 4 {
                0.0 // unbounded "at": recency is meaningless
            } else {
                0.35 * (-age_days / 180.0).exp()
            };

            let superseded_penalty = if !ev.key().is_empty()
                && newest
                    .get(ev.key())
                    .is_some_and(|&head| head > (ev.effective(), record.seq()))
            {
                1.25
            } else {
                0.0
            };

            let total = lexical + key_match + phrase + recency - superseded_penalty;
            AttentionScore {
                seq: record.seq(),
                total,
                weight: 0.0,
                lexical,
                key_match,
                phrase,
                recency,
                superseded_penalty,
                activation: 0.0,
                matched_terms: matched,
            }
        })
        .collect()
}

/// Fill softmax weights over the given scores (temperature 1.0).
pub(crate) fn apply_softmax(scores: &mut [AttentionScore]) {
    if scores.is_empty() {
        return;
    }
    let max = scores
        .iter()
        .map(|s| s.total)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for s in scores.iter_mut() {
        s.weight = (s.total - max).exp();
        sum += s.weight;
    }
    if sum > 0.0 {
        for s in scores.iter_mut() {
            s.weight /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arabic_normalization_folds_variants() {
        assert_eq!(terms("القهوة"), terms("القهوه"));
        assert_eq!(terms("أحمد"), terms("احمد"));
        assert_eq!(terms("مدرسة"), terms("مدرسه"));
        assert_eq!(terms("القَهْوَة"), terms("القهوه"));
        assert_eq!(terms("السيارة"), terms("سياره"));
        assert_eq!(terms("العميل"), terms("عميل"));
    }

    #[test]
    fn english_light_stemming() {
        assert_eq!(terms("invoices"), terms("invoice"));
        assert_eq!(terms("running"), vec!["runn".to_string()]);
        assert_eq!(terms("deliveries"), terms("delivery"));
    }

    #[test]
    fn trigram_similarity_bounds() {
        assert!((trigram_dice("قهوه", "قهوه") - 1.0).abs() < 1e-9);
        assert!(trigram_dice("سكر", "ملح") < 0.55);
    }
}

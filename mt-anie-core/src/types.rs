//! Behavioral contract types, mirroring reference-python/mt_anie/types.py exactly:
//! same bounds, same error messages.
//!
//! Fields are private and construction goes through the validating
//! constructors, mirroring Python's frozen dataclasses with
//! `__post_init__`: a value that exists has passed validation, so no
//! caller can bypass bounds (e.g. `SearchPolicy` seeds) by writing a
//! field directly.

use crate::unicode_tables::{is_space, is_word};
use std::fmt;

pub(crate) const MAX_CHATS: usize = 1024;
pub(crate) const MAX_TEXT: usize = 16384;
pub(crate) const MAX_HOPS: i64 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Python ValueError (including json.JSONDecodeError).
    Value(String),
    /// Python TypeError (e.g. `tuple(json.loads('123'))`).
    Type(String),
    /// Python PermissionError.
    Permission(String),
    /// Python query_limits.QueryStopped (a TimeoutError).
    QueryStopped,
    /// Python sqlite3 errors.
    Sqlite(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Value(m) | Error::Type(m) | Error::Permission(m) | Error::Sqlite(m) => {
                write!(f, "{m}")
            }
            Error::QueryStopped => write!(f, "query limit reached"),
        }
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn value(msg: &str) -> Error {
    Error::Value(msg.to_string())
}

/// Python `ident`: nonempty, at most 128 characters (code points), no NUL.
pub(crate) fn ident(v: &str) -> Result<()> {
    if v.is_empty() || v.chars().count() > 128 || v.contains('\0') {
        return Err(value(
            "expected nonempty identifier of at most 128 characters",
        ));
    }
    Ok(())
}

/// A trusted adapter must construct this from authenticated authorization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Access {
    tenant: String,
    read: Vec<String>,
    write: Vec<String>,
}

impl Access {
    pub fn new(tenant: &str, read: Vec<String>, write: Vec<String>) -> Result<Self> {
        ident(tenant)?;
        for group in [&read, &write] {
            if group.len() > MAX_CHATS {
                return Err(value("invalid grant list"));
            }
            for chat in group {
                ident(chat)?;
            }
        }
        Ok(Self {
            tenant: tenant.to_string(),
            read,
            write,
        })
    }

    pub fn tenant(&self) -> &str {
        &self.tenant
    }
    pub fn read(&self) -> &[String] {
        &self.read
    }
    pub fn write(&self) -> &[String] {
        &self.write
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Evidence {
    id: String,
    chat: String,
    body: String,
    key: String,
    effective: i64,
    links: Vec<String>,
}

impl Evidence {
    pub fn new(
        id: &str,
        chat: &str,
        body: &str,
        key: &str,
        effective: i64,
        links: Vec<String>,
    ) -> Result<Self> {
        Self::from_stored(id, chat, body, key, Some(effective), links)
    }

    /// Validation for a row read back from storage, in Python
    /// `Evidence.__post_init__` order. `effective: None` represents a
    /// stored value that is not an integer (NULL / REAL / non-numeric
    /// TEXT), which Python rejects with "invalid effective timestamp"
    /// after the id/chat/key/body checks and before the links checks.
    pub(crate) fn from_stored(
        id: &str,
        chat: &str,
        body: &str,
        key: &str,
        effective: Option<i64>,
        links: Vec<String>,
    ) -> Result<Self> {
        ident(id)?;
        ident(chat)?;
        if !key.is_empty() {
            ident(key)?;
        }
        let body_len = body.chars().count();
        if body_len == 0 || body_len > MAX_TEXT {
            return Err(value("invalid evidence size"));
        }
        // effective is i64 by construction: Python's -2^63 <= x < 2^63.
        let effective = effective.ok_or_else(|| value("invalid effective timestamp"))?;
        if links.len() > 8 {
            return Err(value("invalid dependency list"));
        }
        for k in &links {
            ident(k)?;
        }
        Ok(Self {
            id: id.to_string(),
            chat: chat.to_string(),
            body: body.to_string(),
            key: key.to_string(),
            effective,
            links,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn chat(&self) -> &str {
        &self.chat
    }
    pub fn body(&self) -> &str {
        &self.body
    }
    pub fn key(&self) -> &str {
        &self.key
    }
    pub fn effective(&self) -> i64 {
        self.effective
    }
    pub fn links(&self) -> &[String] {
        &self.links
    }

    /// Python `Record.cost`: len(TERMS.findall(body)) + 1 where
    /// TERMS = [^\W_]+(?:_[^\W_]+)*|[^\s\w]  (unicode).
    pub fn cost(&self) -> i64 {
        terms_count(&self.body) as i64 + 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Recent,
    Bm25,
    Temporal,
    Graph,
    /// Attention-inspired explainable ranking (see attention.rs).
    /// Opt-in: existing modes keep their exact previous behavior.
    Attention,
    /// Attention ranking plus deterministic spreading activation
    /// over declared evidence links.
    Spreading,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "recent" => Ok(Mode::Recent),
            "bm25" => Ok(Mode::Bm25),
            "temporal" => Ok(Mode::Temporal),
            "graph" => Ok(Mode::Graph),
            "attention" => Ok(Mode::Attention),
            "spreading" => Ok(Mode::Spreading),
            _ => Err(value("invalid policy")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchPolicy {
    mode: Mode,
    budget: i64,
    seeds: i64,
    hops: i64,
}

impl SearchPolicy {
    pub fn new(mode: Mode, budget: i64, seeds: i64, hops: i64) -> Result<Self> {
        for (v, lo, hi) in [(budget, 1, 1_000_000), (seeds, 1, 64), (hops, 0, MAX_HOPS)] {
            if v < lo || v > hi {
                return Err(value("invalid resource policy"));
            }
        }
        Ok(Self {
            mode,
            budget,
            seeds,
            hops,
        })
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn budget(&self) -> i64 {
        self.budget
    }
    pub fn seeds(&self) -> i64 {
        self.seeds
    }
    pub fn hops(&self) -> i64 {
        self.hops
    }
}

impl Default for SearchPolicy {
    fn default() -> Self {
        Self {
            mode: Mode::Graph,
            budget: 320,
            seeds: 12,
            hops: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    text: String,
    at: i64,
    known: i64,
    required: Vec<String>,
    policy: SearchPolicy,
}

impl Query {
    pub fn new(
        text: &str,
        at: i64,
        known: i64,
        required: Vec<String>,
        policy: SearchPolicy,
    ) -> Result<Self> {
        if text.chars().count() > 4096 {
            return Err(value("invalid query"));
        }
        if required.len() > 32 {
            return Err(value("invalid required-key list"));
        }
        for k in &required {
            ident(k)?;
        }
        Ok(Self {
            text: text.to_string(),
            at,
            known,
            required,
            policy,
        })
    }

    /// Python defaults: at = now (unix seconds), known = i64::MAX.
    pub fn simple(text: &str) -> Result<Self> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Self::new(text, now, i64::MAX, Vec::new(), SearchPolicy::default())
    }

    /// Bitemporal query: facts effective at `valid_at`, as recorded
    /// up to `recorded_seq`. Equivalent to `Query::new` with
    /// at=valid_at and known=recorded_seq; the names make the two
    /// time axes explicit at call sites.
    pub fn as_of(
        text: &str,
        valid_at: i64,
        recorded_seq: i64,
        required: Vec<String>,
        policy: SearchPolicy,
    ) -> Result<Self> {
        Self::new(text, valid_at, recorded_seq, required, policy)
    }
    pub fn valid_at(&self) -> i64 {
        self.at
    }
    pub fn recorded_seq(&self) -> i64 {
        self.known
    }
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn at(&self) -> i64 {
        self.at
    }
    pub fn known(&self) -> i64 {
        self.known
    }
    pub fn required(&self) -> &[String] {
        &self.required
    }
    pub fn policy(&self) -> SearchPolicy {
        self.policy
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    seq: i64,
    evidence: Evidence,
}

impl Record {
    pub(crate) fn new(seq: i64, evidence: Evidence) -> Self {
        Self { seq, evidence }
    }

    pub fn seq(&self) -> i64 {
        self.seq
    }
    pub fn evidence(&self) -> &Evidence {
        &self.evidence
    }

    /// Python: len(TERMS.findall(body)) + 1 where
    /// TERMS = [^\W_]+(?:_[^\W_]+)*|[^\s\w]  (unicode).
    pub fn cost(&self) -> i64 {
        self.evidence.cost()
    }
}

/// Count matches of Python TERMS = [^\W_]+(?:_[^\W_]+)*|[^\s\w],
/// with \w / \s classified by the pinned CPython tables (see
/// unicode_tables.rs), NOT by Rust's char classification: e.g. Arabic
/// harakat are not \w in CPython, so each counts as its own [^\s\w]
/// term and splits the surrounding word.
pub(crate) fn terms_count(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let word = |c: char| is_word(c) && c != '_';
    let mut i = 0;
    let mut count = 0;
    while i < chars.len() {
        let c = chars[i];
        if word(c) {
            // [^\W_]+ (?: _ [^\W_]+ )*
            count += 1;
            while i < chars.len() && word(chars[i]) {
                i += 1;
            }
            while i + 1 < chars.len() && chars[i] == '_' && word(chars[i + 1]) {
                i += 1; // underscore
                while i < chars.len() && word(chars[i]) {
                    i += 1;
                }
            }
        } else if !is_space(c) && !is_word(c) {
            // [^\s\w]
            count += 1;
            i += 1;
        } else {
            i += 1;
        }
    }
    count
}

/// Words for the FTS query: Python re.findall(r"[^\W_]+", text),
/// deduplicated in first-seen order, at most 32.
pub(crate) fn fts_words(text: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if is_word(c) && c != '_' {
            current.push(c);
        } else if !current.is_empty() {
            if !words.contains(&current) {
                words.push(current.clone());
            }
            current.clear();
            if words.len() >= 32 {
                return words;
            }
        }
    }
    if !current.is_empty() && !words.contains(&current) && words.len() < 32 {
        words.push(current);
    }
    words
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    records: Vec<Record>,
    state: String,
    units: i64,
    scores: Vec<crate::attention::AttentionScore>,
}

impl SearchResult {
    pub(crate) fn new(records: Vec<Record>, state: String, units: i64) -> Self {
        Self {
            records,
            state,
            units,
            scores: Vec::new(),
        }
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }
    pub fn state(&self) -> &str {
        &self.state
    }
    pub fn units(&self) -> i64 {
        self.units
    }
    /// Explainable attention scores aligned with `records()`.
    /// Empty unless the policy mode is `Mode::Attention` or `Mode::Spreading`.
    pub fn scores(&self) -> &[crate::attention::AttentionScore] {
        &self.scores
    }
    pub(crate) fn set_scores(&mut self, scores: Vec<crate::attention::AttentionScore>) {
        self.scores = scores;
    }
    pub fn ids(&self) -> Vec<&str> {
        self.records.iter().map(|r| r.evidence.id()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unicode_tables::{SPACE_RANGES, WORD_RANGES};

    #[test]
    fn unicode_tables_well_formed() {
        assert_eq!(WORD_RANGES.len(), 748);
        assert_eq!(SPACE_RANGES.len(), 10);
        for table in [WORD_RANGES, SPACE_RANGES] {
            for w in table.windows(2) {
                assert!(w[0].0 <= w[0].1 && w[0].1 < w[1].0, "ranges sorted/disjoint");
            }
        }
    }

    #[test]
    fn unicode_classification_matches_cpython_samples() {
        // (code point, is \w, is \s) verified against CPython 3.12 /
        // Unicode 15.0.0. Includes harakat (not \w despite Rust
        // is_alphanumeric), \x1c-\x1f (isspace in CPython, not in Rust
        // is_whitespace), connector punctuation (not \w in CPython),
        // and other class boundaries.
        let cases: &[(u32, bool, bool)] = &[
            (0x30, true, false),   // 0
            (0x5F, true, false),   // _
            (0xAA, true, false),   // ª
            (0xB7, false, false),  // · middle dot
            (0x387, false, false), // ·
            (0x1369, true, false), // Ethiopic digit
            (0x19DA, true, false), // New Tai Lue digit
            (0x203F, false, false), // ‿ connector punctuation
            (0x2054, false, false), // ⁔
            (0xFF3F, false, false), // ＿ fullwidth low line
            (0x064B, false, false), // Arabic fathatan (haraka)
            (0x064E, false, false), // fatha
            (0x0651, false, false), // shadda
            (0x0652, false, false), // sukun
            (0x0670, false, false), // superscript alef
            (0x0645, true, false),  // م
            (0x09, false, true),    // \t
            (0x0B, false, true),    // \v
            (0x1C, false, true),    // file separator: CPython isspace
            (0x1D, false, true),
            (0x1E, false, true),
            (0x1F, false, true),
            (0x20, false, true),
            (0x85, false, true),   // NEL
            (0xA0, false, true),   // NBSP
            (0x1680, false, true), // ogham space
            (0x2000, false, true),
            (0x2007, false, true),
            (0x200B, false, false), // zero-width space: neither
            (0x2028, false, true),
            (0x2029, false, true),
            (0x202F, false, true),
            (0x205F, false, true),
            (0x3000, false, true),
            (0xFEFF, false, false), // BOM: neither
            (0x0301, false, false), // combining acute: not \w in CPython
            (0x1F600, false, false), // emoji
            (0x10FFFF, false, false),
        ];
        for &(cp, word, space) in cases {
            let c = char::from_u32(cp).unwrap();
            assert_eq!(is_word(c), word, "is_word U+{cp:04X}");
            assert_eq!(is_space(c), space, "is_space U+{cp:04X}");
        }
    }

    #[test]
    fn unicode_lookup_correct_at_every_range_boundary() {
        // Binary search must agree with table membership at lo-1, lo,
        // hi, hi+1 for every range (tables themselves are generated
        // from and verified against CPython by the generator).
        for (table, f) in [
            (WORD_RANGES, is_word as fn(char) -> bool),
            (SPACE_RANGES, is_space as fn(char) -> bool),
        ] {
            for &(lo, hi) in table {
                for cp in [lo.wrapping_sub(1), lo, hi, hi + 1] {
                    if cp > 0x10FFFF {
                        continue;
                    }
                    let Some(c) = char::from_u32(cp) else { continue };
                    let expected = table.iter().any(|&(l, h)| l <= cp && cp <= h);
                    assert_eq!(f(c), expected, "U+{cp:04X}");
                }
            }
        }
    }

    #[test]
    fn vocalised_arabic_cost_and_fts_words() {
        // Python: TERMS.findall('مُدَّةُ الِاحْتِفَاظِ') has 17 terms,
        // so cost is 18; harakat split words for FTS too.
        let e = Evidence::new("i", "a", "مُدَّةُ الِاحْتِفَاظِ", "", 1, vec![]).unwrap();
        assert_eq!(e.cost(), 18);
        assert_eq!(fts_words("مُدَّة"), vec!["م", "د", "ة"]);
        assert_eq!(
            fts_words("مُدَّةُ الِاحْتِفَاظِ"),
            vec!["م", "د", "ة", "ال", "اح", "ت", "ف", "اظ"]
        );
    }

    #[test]
    fn fts_keeps_first_32_distinct_words() {
        let words: Vec<_> = (0..34).map(|i| format!("Z{i}")).collect();
        let input = format!("Z0_Z0 {}", words.join(" "));
        assert_eq!(fts_words(&input), words[..32]);
    }

    #[test]
    fn terms_count_samples() {
        // Verified against Python TERMS.findall lengths.
        assert_eq!(terms_count("hello world"), 2);
        assert_eq!(terms_count("hello, world!"), 4);
        assert_eq!(terms_count("a_b c__d _e f_"), 5);
        assert_eq!(terms_count(""), 0);
        assert_eq!(terms_count("___"), 0);
        assert_eq!(terms_count("a\u{1c}b"), 2); // \x1c is \s in CPython
    }
}

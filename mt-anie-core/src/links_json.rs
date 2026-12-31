//! Python `json.dumps(tuple)` / `tuple(json.loads(text))` compatibility
//! for the links column, so a database written by either implementation
//! reads identically in both — including a corrupted or foreign-written
//! column, which must fail exactly where Python fails (fail closed,
//! never silently treated as "no links").
//!
//! `tuple(json.loads(x))` semantics, verified against the reference
//! Python core:
//! - array  -> its elements (`["a"]` -> `("a",)`)
//! - object -> its keys in insertion order (`{"a":1}` -> `("a",)`,
//!   a valid link list; search then finds link "a" unresolved)
//! - string -> its characters (`"ab"` -> `("a", "b")`)
//! - number / bool / null -> TypeError "'int' object is not iterable"
//!   (etc.)
//! - anything that is not strict JSON -> json.JSONDecodeError
//!   (a ValueError), including trailing garbage and bad escapes.
//!
//! Non-string elements (e.g. `[1]`) survive parsing and are then
//! rejected by Evidence validation (`ident` on a non-string), in
//! Evidence's validation order; see `loads`.
//!
//! One deliberate deviation: a lone surrogate escape (`"\ud800"`)
//! parses in Python into a surrogate code point that a Rust `String`
//! cannot represent. Python then fails later (UnicodeEncodeError when
//! the link is bound into a query); we reject it at parse time with a
//! ValueError instead of substituting a replacement character.

mod encoding;
pub(crate) use encoding::decode;
use crate::types::{Error, Result};

/// json.dumps with ensure_ascii=True (Python default): `["k1", "k2"]`.
pub(crate) fn dumps(links: &[String]) -> String {
    let mut out = String::from("[");
    for (i, link) in links.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        for c in link.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{08}' => out.push_str("\\b"),
                '\u{0c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c if (c as u32) < 0x7f => out.push(c),
                c => {
                    let mut buf = [0u16; 2];
                    for unit in c.encode_utf16(&mut buf) {
                        out.push_str(&format!("\\u{unit:04x}"));
                    }
                }
            }
        }
        out.push('"');
    }
    out.push(']');
    out
}

/// One element of `tuple(json.loads(text))`. Non-string elements are
/// kept as a marker so Evidence validation rejects them in its own
/// order (length check before per-link `ident`), exactly as Python:
/// `Evidence(..., links=(1,))` raises the ident ValueError, while a
/// 9-element list raises "invalid dependency list" first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Link {
    Str(String),
    NonStr,
}

impl Link {
    /// The string handed to Evidence validation. A non-string becomes
    /// the empty string, which `ident` rejects with the same message
    /// Python's `ident(1)` produces.
    pub(crate) fn into_evidence_string(self) -> String {
        match self {
            Link::Str(s) => s,
            Link::NonStr => String::new(),
        }
    }
}

enum Value {
    Null,
    Bool,
    Int,
    Float,
    Str(String),
    Array(Vec<Value>),
    /// Keys only, deduplicated keeping first-insertion order, as in a
    /// Python dict. Values are parsed (and must be valid JSON) but
    /// discarded: `tuple(dict)` yields keys.
    Object(Vec<String>),
}

impl Value {
    fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "NoneType",
            Value::Bool => "bool",
            Value::Int => "int",
            Value::Float => "float",
            Value::Str(_) => "str",
            Value::Array(_) => "list",
            Value::Object(_) => "dict",
        }
    }
}

/// `tuple(json.loads(text))`, strictly.
pub(crate) fn loads(text: &str) -> Result<Vec<Link>> {
    let mut parser = Parser {
        chars: text.chars().collect(),
        pos: 0,
    };
    let value = parser.parse_document()?;
    match value {
        Value::Array(items) => Ok(items
            .into_iter()
            .map(|v| match v {
                Value::Str(s) => Link::Str(s),
                _ => Link::NonStr,
            })
            .collect()),
        Value::Object(keys) => Ok(keys.into_iter().map(Link::Str).collect()),
        Value::Str(s) => Ok(s.chars().map(|c| Link::Str(c.to_string())).collect()),
        other => Err(Error::Type(format!(
            "'{}' object is not iterable",
            other.type_name()
        ))),
    }
}

/// Recursion cap for nested arrays/objects. CPython's C scanner
/// accepts deeper nesting, but anything nested that deep is either
/// rejected by Evidence validation anyway or is a corrupt column;
/// the cap keeps a hostile column from overflowing the stack.
const MAX_DEPTH: usize = 512;

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn error(&self, msg: &str, at: usize) -> Error {
        // Python JSONDecodeError format: "<msg>: line L column C (char N)".
        let mut line = 1usize;
        let mut line_start = 0usize;
        for (i, c) in self.chars.iter().enumerate().take(at) {
            if *c == '\n' {
                line += 1;
                line_start = i + 1;
            }
        }
        Error::Value(format!(
            "{msg}: line {line} column {} (char {at})",
            at - line_start + 1
        ))
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        // Python json whitespace: space, tab, newline, carriage return.
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.pos += 1;
        }
    }

    fn parse_document(&mut self) -> Result<Value> {
        let value = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.chars.len() {
            return Err(self.error("Extra data", self.pos));
        }
        Ok(value)
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value> {
        self.skip_ws();
        let start = self.pos;
        match self.peek() {
            Some('[') => self.parse_array(depth),
            Some('{') => self.parse_object(depth),
            Some('"') => Ok(Value::Str(self.parse_string()?)),
            Some('t') => self.literal("true", Value::Bool),
            Some('f') => self.literal("false", Value::Bool),
            Some('n') => self.literal("null", Value::Null),
            // Python's json accepts these non-standard constants.
            Some('N') => self.literal("NaN", Value::Float),
            Some('I') => self.literal("Infinity", Value::Float),
            Some('-') | Some('0'..='9') => self.parse_number(),
            _ => Err(self.error("Expecting value", start)),
        }
    }

    fn literal(&mut self, word: &str, value: Value) -> Result<Value> {
        let start = self.pos;
        for expected in word.chars() {
            if self.peek() != Some(expected) {
                return Err(self.error("Expecting value", start));
            }
            self.pos += 1;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value> {
        // Python json number grammar; a '.' or exponent marker not
        // followed by digits is not consumed, so "1." parses as 1
        // followed by extra data, exactly as in CPython.
        let start = self.pos;
        if self.peek() == Some('-') {
            if self.chars[self.pos..].starts_with(&['-', 'I']) {
                return self.literal("-Infinity", Value::Float);
            }
            self.pos += 1;
        }
        match self.peek() {
            Some('0') => self.pos += 1,
            Some('1'..='9') => {
                while matches!(self.peek(), Some('0'..='9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.error("Expecting value", start)),
        }
        let mut is_float = false;
        if self.peek() == Some('.')
            && matches!(self.chars.get(self.pos + 1), Some('0'..='9'))
        {
            is_float = true;
            self.pos += 1;
            while matches!(self.peek(), Some('0'..='9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            let mut lookahead = self.pos + 1;
            if matches!(self.chars.get(lookahead), Some('+' | '-')) {
                lookahead += 1;
            }
            if matches!(self.chars.get(lookahead), Some('0'..='9')) {
                is_float = true;
                self.pos = lookahead;
                while matches!(self.peek(), Some('0'..='9')) {
                    self.pos += 1;
                }
            }
        }
        // CPython 3.12's default decimal conversion limit applies even
        // when the value is later discarded by tuple(dict).
        let digits = self.pos - start - usize::from(self.chars[start] == '-');
        if !is_float && digits > 4300 {
            return Err(Error::Value(format!(
                "Exceeds the limit (4300 digits) for integer string conversion: value has {digits} digits"
            )));
        }
        Ok(if is_float { Value::Float } else { Value::Int })
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value> {
        if depth >= MAX_DEPTH {
            return Err(self.error("Expecting value", self.pos));
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some(']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.error("Expecting ',' delimiter", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value> {
        if depth >= MAX_DEPTH {
            return Err(self.error("Expecting value", self.pos));
        }
        self.pos += 1; // '{'
        let mut keys: Vec<String> = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok(Value::Object(keys));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some('"') {
                return Err(self.error(
                    "Expecting property name enclosed in double quotes",
                    self.pos,
                ));
            }
            let key = self.parse_string()?;
            if !keys.contains(&key) {
                keys.push(key);
            }
            self.skip_ws();
            if self.peek() != Some(':') {
                return Err(self.error("Expecting ':' delimiter", self.pos));
            }
            self.pos += 1;
            self.parse_value(depth + 1)?;
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some('}') => {
                    self.pos += 1;
                    return Ok(Value::Object(keys));
                }
                _ => return Err(self.error("Expecting ',' delimiter", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        let start = self.pos;
        self.pos += 1; // opening quote
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(self.error("Unterminated string starting at", start));
            };
            self.pos += 1;
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let esc_at = self.pos;
                    let Some(esc) = self.peek() else {
                        return Err(self.error("Unterminated string starting at", start));
                    };
                    self.pos += 1;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{08}'),
                        'f' => out.push('\u{0c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => out.push(self.parse_unicode_escape(esc_at)?),
                        _ => return Err(self.error("Invalid \\escape", esc_at)),
                    }
                }
                c if (c as u32) < 0x20 => {
                    return Err(self.error("Invalid control character at", self.pos - 1));
                }
                c => out.push(c),
            }
        }
    }

    fn hex4(&mut self, esc_at: usize) -> Result<u32> {
        let mut code = 0u32;
        for _ in 0..4 {
            let digit = self
                .peek()
                .and_then(|c| c.to_digit(16))
                .ok_or_else(|| self.error("Invalid \\uXXXX escape", esc_at))?;
            code = code * 16 + digit;
            self.pos += 1;
        }
        Ok(code)
    }

    fn parse_unicode_escape(&mut self, esc_at: usize) -> Result<char> {
        let code = self.hex4(esc_at)?;
        if (0xd800..0xdc00).contains(&code) {
            // High surrogate: only a following \uDC00-\uDFFF forms a
            // character. A lone surrogate is representable in Python
            // but not in a Rust String; reject rather than substitute.
            if self.peek() == Some('\\')
                && self.chars.get(self.pos + 1) == Some(&'u')
            {
                self.pos += 2;
                // A malformed following escape is a JSON error in
                // Python even after a lone high surrogate.
                let low = self.hex4(self.pos - 1)?;
                if (0xdc00..0xe000).contains(&low) {
                    let combined = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                    return Ok(char::from_u32(combined).unwrap_or('\u{fffd}'));
                }
            }
            return Err(self.error("Lone surrogate in \\uXXXX escape", esc_at));
        }
        if (0xdc00..0xe000).contains(&code) {
            return Err(self.error("Lone surrogate in \\uXXXX escape", esc_at));
        }
        Ok(char::from_u32(code).unwrap_or('\u{fffd}'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(text: &str) -> Result<Vec<String>> {
        Ok(loads(text)?
            .into_iter()
            .map(|l| l.into_evidence_string())
            .collect())
    }

    #[test]
    fn tuple_semantics_match_python() {
        assert_eq!(strings(r#"["a", "b"]"#).unwrap(), ["a", "b"]);
        assert_eq!(strings("[]").unwrap(), Vec::<String>::new());
        // Object -> keys in insertion order, duplicates collapsed.
        assert_eq!(strings(r#"{"a":1}"#).unwrap(), ["a"]);
        assert_eq!(strings(r#"{"b":1,"a":2,"b":3}"#).unwrap(), ["b", "a"]);
        // String -> characters.
        assert_eq!(strings(r#""ab""#).unwrap(), ["a", "b"]);
        assert_eq!(strings(r#""""#).unwrap(), Vec::<String>::new());
        // Scalars -> TypeError, with Python's message.
        for (text, msg) in [
            ("123", "'int' object is not iterable"),
            ("1.5", "'float' object is not iterable"),
            ("1e2", "'float' object is not iterable"),
            ("true", "'bool' object is not iterable"),
            ("null", "'NoneType' object is not iterable"),
            ("NaN", "'float' object is not iterable"),
            ("-Infinity", "'float' object is not iterable"),
        ] {
            match loads(text) {
                Err(Error::Type(m)) => assert_eq!(m, msg, "{text}"),
                other => panic!("{text}: expected TypeError, got {other:?}"),
            }
        }
    }

    #[test]
    fn strict_json_rejects_garbage() {
        for text in [
            "garbage",
            "",
            "[\"a\",]",
            "[\"a\"] trailing",
            "['a']",
            "[\"a\" \"b\"]",
            "[\"\\x\"]",
            "[\"\u{01}\"]",
            "{\"a\":}",
            "{a:1}",
            "{\"a\" 1}",
            "01",
            "+1",
            ".5",
            "1.",
            "[1 2]",
            "[\"unterminated]",
            "[\"\\u12\"]",
            "[\"\\ud800\"]", // lone surrogate: documented deviation
            "[\"\\udc00\"]",
        ] {
            match loads(text) {
                Err(Error::Value(_)) => {}
                other => panic!("{text:?}: expected ValueError, got {other:?}"),
            }
        }
        // Python's exact message for the common corrupt case.
        match loads("garbage") {
            Err(Error::Value(m)) => {
                assert_eq!(m, "Expecting value: line 1 column 1 (char 0)")
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn non_string_elements_marked_for_evidence_validation() {
        assert_eq!(loads("[1]").unwrap(), [Link::NonStr]);
        assert_eq!(loads("[[\"a\"]]").unwrap(), [Link::NonStr]);
        assert_eq!(loads("[null]").unwrap(), [Link::NonStr]);
        assert_eq!(loads("[{\"a\":1}]").unwrap(), [Link::NonStr]);
    }

    #[test]
    fn escapes_and_surrogate_pairs() {
        assert_eq!(strings(r#"["\ud83d\ude00"]"#).unwrap(), ["😀"]);
        assert_eq!(strings(r#"["a\/b\n\t\"\\"]"#).unwrap(), ["a/b\n\t\"\\"]);
        assert_eq!(strings(" [ \"a\" ] ").unwrap(), ["a"]);
    }

    #[test]
    fn dumps_round_trip() {
        let links = vec!["k1".to_string(), "سرية".to_string(), "a\"b".to_string()];
        assert_eq!(strings(&dumps(&links)).unwrap(), links);
        assert_eq!(dumps(&[]), "[]");
    }
}

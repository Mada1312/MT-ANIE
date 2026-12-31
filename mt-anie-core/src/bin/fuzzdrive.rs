//! Differential-fuzz driver: reads JSON-lines ops (parity/fuzz_differential.py)
//! on stdin, prints canonical result lines identical to the Python driver.
use mt_anie_core::*;
use std::io::BufRead;

// Minimal strict JSON value parser (objects/arrays/strings/numbers/bools/null).
#[derive(Debug, Clone)]
enum J {
    S(String),
    N(i64),
    A(Vec<J>),
    O(Vec<(String, J)>),
    B,
    Null,
}
impl J {
    fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::O(pairs) => pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v),
            _ => None,
        }
    }
    fn s(&self) -> &str {
        match self {
            J::S(v) => v,
            _ => "",
        }
    }
    fn n(&self) -> i64 {
        match self {
            J::N(v) => *v,
            _ => 0,
        }
    }
    fn strs(&self) -> Vec<String> {
        match self {
            J::A(items) => items.iter().map(|i| i.s().to_string()).collect(),
            _ => Vec::new(),
        }
    }
}

struct P<'a> {
    chars: Vec<char>,
    i: usize,
    _m: std::marker::PhantomData<&'a ()>,
}
impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.chars.len() && self.chars[self.i].is_whitespace() {
            self.i += 1;
        }
    }
    fn value(&mut self) -> J {
        self.ws();
        match self.chars.get(self.i) {
            Some('{') => {
                self.i += 1;
                let mut pairs = Vec::new();
                loop {
                    self.ws();
                    if self.chars.get(self.i) == Some(&'}') {
                        self.i += 1;
                        break;
                    }
                    let key = match self.value() {
                        J::S(s) => s,
                        _ => panic!("object key"),
                    };
                    self.ws();
                    assert_eq!(self.chars.get(self.i), Some(&':'));
                    self.i += 1;
                    let v = self.value();
                    pairs.push((key, v));
                    self.ws();
                    if self.chars.get(self.i) == Some(&',') {
                        self.i += 1;
                    }
                }
                J::O(pairs)
            }
            Some('[') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.chars.get(self.i) == Some(&']') {
                        self.i += 1;
                        break;
                    }
                    items.push(self.value());
                    self.ws();
                    if self.chars.get(self.i) == Some(&',') {
                        self.i += 1;
                    }
                }
                J::A(items)
            }
            Some('"') => J::S(self.string()),
            Some('t') => {
                self.i += 4;
                J::B
            }
            Some('f') => {
                self.i += 5;
                J::B
            }
            Some('n') => {
                self.i += 4;
                J::Null
            }
            _ => {
                let start = self.i;
                while self.i < self.chars.len()
                    && (self.chars[self.i].is_ascii_digit() || self.chars[self.i] == '-')
                {
                    self.i += 1;
                }
                let text: String = self.chars[start..self.i].iter().collect();
                J::N(text.parse().unwrap_or(0))
            }
        }
    }
    fn string(&mut self) -> String {
        assert_eq!(self.chars.get(self.i), Some(&'"'));
        self.i += 1;
        let mut out = String::new();
        while self.i < self.chars.len() && self.chars[self.i] != '"' {
            let c = self.chars[self.i];
            self.i += 1;
            if c == '\\' {
                let e = self.chars[self.i];
                self.i += 1;
                match e {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'b' => out.push('\u{08}'),
                    'f' => out.push('\u{0c}'),
                    'u' => {
                        let hex: String = self.chars[self.i..self.i + 4].iter().collect();
                        self.i += 4;
                        let mut code = u32::from_str_radix(&hex, 16).unwrap();
                        if (0xd800..0xdc00).contains(&code)
                            && self.chars.get(self.i) == Some(&'\\')
                            && self.chars.get(self.i + 1) == Some(&'u')
                        {
                            let hex2: String =
                                self.chars[self.i + 2..self.i + 6].iter().collect();
                            let low = u32::from_str_radix(&hex2, 16).unwrap();
                            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                            self.i += 6;
                        }
                        out.push(char::from_u32(code).unwrap());
                    }
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
        }
        self.i += 1;
        out
    }
}

fn err_line(e: &Error) -> String {
    match e {
        Error::Value(m) => format!("error ValueError: {m}"),
        Error::Permission(m) => format!("error PermissionError: {m}"),
        Error::QueryStopped => "error QueryStopped: query limit reached".into(),
        Error::Sqlite(m) => format!("error OperationalError: {m}"),
        Error::Type(m) => format!("error TypeError: {m}"),
    }
}

fn main() {
    let dir = std::env::temp_dir().join(format!("mt-anie-fuzzdrive-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut m = Memory::open(&dir.join("db")).unwrap();
    let acl = Access::new("t", vec!["a".into(), "b".into()], vec!["a".into(), "b".into()]).unwrap();
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let mut p = P {
            chars: line.chars().collect(),
            i: 0,
            _m: std::marker::PhantomData,
        };
        let op = p.value();
        let result: std::result::Result<String, Error> = (|| {
            match op.get("op").map(|v| v.s()).unwrap_or("") {
                "put" => {
                    let e = Evidence::new(
                        op.get("id").unwrap().s(),
                        op.get("chat").unwrap().s(),
                        op.get("body").unwrap().s(),
                        op.get("key").unwrap().s(),
                        op.get("eff").unwrap().n(),
                        op.get("links").unwrap().strs(),
                    )?;
                    Ok(format!("put seq={}", m.put(&acl, &e)?))
                }
                "search" => {
                    let policy = SearchPolicy::new(
                        Mode::parse(op.get("mode").unwrap().s())?,
                        op.get("budget").unwrap().n(),
                        op.get("seeds").unwrap().n(),
                        op.get("hops").unwrap().n(),
                    )?;
                    let q = Query::new(
                        op.get("text").unwrap().s(),
                        op.get("at").unwrap().n(),
                        op.get("known").unwrap().n(),
                        op.get("required").unwrap().strs(),
                        policy,
                    )?;
                    let r = m.search(&acl, &q)?;
                    Ok(format!(
                        "search ids={} state={} units={}",
                        r.ids().join(","),
                        r.state(),
                        r.units()
                    ))
                }
                _ => {
                    m.forget(&acl, op.get("chat").unwrap().s())?;
                    Ok("forget ok".into())
                }
            }
        })();
        match result {
            Ok(line) => println!("{line}"),
            Err(e) => println!("{}", err_line(&e)),
        }
    }
}

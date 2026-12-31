use crate::types::{Error, Result};

// Match json.loads(bytes) encoding detection. Check UTF-32 first because
// the little-endian BOM starts with the UTF-16 little-endian BOM.
pub(crate) fn decode(bytes: &[u8]) -> Result<String> {
    match bytes {
        [0xff, 0xfe, 0, 0, rest @ ..] => utf32(rest, true),
        [0, 0, 0xfe, 0xff, rest @ ..] => utf32(rest, false),
        [0xff, 0xfe, rest @ ..] => utf16(rest, true),
        [0xfe, 0xff, rest @ ..] => utf16(rest, false),
        [0, 0, _, _, ..] => utf32(bytes, false),
        [0, _, _, _, ..] | [0, _] => utf16(bytes, false),
        [_, 0, 0, 0, ..] => utf32(bytes, true),
        [_, 0, _, _, ..] | [_, 0] => utf16(bytes, true),
        _ => std::str::from_utf8(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes))
            .map(String::from)
            .map_err(|_| invalid()),
    }
}

fn invalid() -> Error {
    Error::Value("invalid Unicode in JSON bytes".into())
}

fn utf16(bytes: &[u8], little: bool) -> Result<String> {
    let (pairs, end) = bytes.as_chunks::<2>();
    if !end.is_empty() {
        return Err(invalid());
    }
    let words = pairs.iter().map(|&b| {
        if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        }
    });
    char::decode_utf16(words)
        .map(|c| c.map_err(|_| invalid()))
        .collect()
}

fn utf32(bytes: &[u8], little: bool) -> Result<String> {
    let (words, end) = bytes.as_chunks::<4>();
    if !end.is_empty() {
        return Err(invalid());
    }
    words
        .iter()
        .map(|&b| {
            let cp = if little {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            };
            char::from_u32(cp).ok_or_else(invalid)
        })
        .collect()
}

//! Hand-written tokenizer and character helpers (port of `textnorm/tokens.py`).
//!
//! The sanitized text is split into four kinds of tokens, each carrying its offsets into the
//! sanitized text. Offsets count **code points** (the reference indexes Python strings, which
//! are code point sequences), so the whole normalizer works on `&[char]` slices rather than on
//! UTF-8 byte offsets; see `README.md` ("Text representation").
//!
//! No Unicode database is used anywhere in the normalizer: the character classes and the case
//! tables below are the explicit tables of the reference, copied verbatim. Case handling is
//! the *simple* one-to-one mapping of the Latin ranges (no `U+00DF` -> `ss` expansion);
//! [`fold`] is the one lower-casing function used by the core and by every language module.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Token kind (`DIGIT` / `LETTER` / `SPACE` / `PUNCT` in the reference).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenKind {
    /// A maximal run of ASCII digits `0-9`.
    Digit,
    /// A maximal run of Latin letters (see [`is_latin_letter`]).
    Letter,
    /// One ASCII space (the sanitizer collapses whitespace, so runs have length 1).
    Space,
    /// Any other single character (punctuation, symbols, U+00A0 group separators, ...).
    Punct,
}

/// One token of the sanitized text. `start`/`end` are code point offsets (`end` exclusive).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// Inclusive code point ranges that count as Latin letters (`_LATIN_LETTER_RANGES`).
const LATIN_LETTER_RANGES: &[(u32, u32)] = &[
    (0x41, 0x5A),     // A-Z
    (0x61, 0x7A),     // a-z
    (0xAA, 0xAA),     // feminine ordinal indicator
    (0xB5, 0xB5),     // micro sign
    (0xBA, 0xBA),     // masculine ordinal indicator
    (0xC0, 0xD6),     // Latin-1 letters (without the multiplication sign)
    (0xD8, 0xF6),     // Latin-1 letters (without the division sign)
    (0xF8, 0x2AF),    // Latin-1 tail, Latin Extended-A/B, IPA extensions
    (0x1E00, 0x1EFF), // Latin Extended Additional
    (0x2C60, 0x2C7F), // Latin Extended-C
    (0xA720, 0xA7FF), // Latin Extended-D
];

/// Simple case pairs of the Latin script as `(first_upper, last_upper, parity, delta)` rules:
/// every code point `u` in `first..=last` with `u % 2 == parity` (`parity = -1`: every code
/// point) is an upper-case letter whose lower-case form is `u + delta` (`_CASE_PAIR_RULES`).
const CASE_PAIR_RULES: &[(u32, u32, i32, u32)] = &[
    (0x41, 0x5A, -1, 0x20),     // A-Z -> a-z
    (0xC0, 0xD6, -1, 0x20),     // Latin-1 A grave .. O diaeresis
    (0xD8, 0xDE, -1, 0x20),     // Latin-1 O stroke .. Thorn
    (0x100, 0x12F, 0, 1),       // Latin Extended-A, even = upper (A macron .. I ogonek)
    (0x132, 0x137, 0, 1),       // IJ .. K cedilla (the dotted/dotless I pair is skipped)
    (0x139, 0x148, 1, 1),       // L acute .. N caron, odd = upper
    (0x14A, 0x177, 0, 1),       // Eng .. Y circumflex, even = upper
    (0x179, 0x17E, 1, 1),       // Z acute .. Z caron, odd = upper
    (0x1CD, 0x1DC, 1, 1),       // Latin Extended-B carons, odd = upper
    (0x1DE, 0x1EF, 0, 1),       // A diaeresis macron .. Ezh caron, even = upper
    (0x1F8, 0x21F, 0, 1),       // N grave .. H caron, even = upper
    (0x222, 0x233, 0, 1),       // Ou .. Y macron, even = upper
    (0x1E00, 0x1E95, 0, 1),     // Latin Extended Additional, even = upper
    (0x1EA0, 0x1EFF, 0, 1),     // Vietnamese letters, even = upper
];

struct CaseTables {
    to_lower: HashMap<char, char>,
    to_upper: HashMap<char, char>,
}

fn case_tables() -> &'static CaseTables {
    static TABLES: OnceLock<CaseTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut to_lower = HashMap::new();
        let mut to_upper = HashMap::new();
        for &(lo, hi, parity, delta) in CASE_PAIR_RULES {
            for u in lo..=hi {
                if parity < 0 || (u % 2) as i32 == parity {
                    let upper = char::from_u32(u).expect("case table code point");
                    let lower = char::from_u32(u + delta).expect("case table code point");
                    to_lower.insert(upper, lower);
                    to_upper.insert(lower, upper);
                }
            }
        }
        to_lower.insert('\u{0178}', '\u{00FF}'); // Y diaeresis
        to_upper.insert('\u{00FF}', '\u{0178}');
        CaseTables { to_lower, to_upper }
    })
}

/// True for a character the normalizer treats as a letter of the Latin script.
pub fn is_latin_letter(ch: char) -> bool {
    let o = ch as u32;
    LATIN_LETTER_RANGES.iter().any(|&(lo, hi)| lo <= o && o <= hi)
}

pub fn is_ascii_digit(ch: char) -> bool {
    ch.is_ascii_digit()
}

pub fn is_alnum(ch: char) -> bool {
    is_ascii_digit(ch) || is_latin_letter(ch)
}

/// A Latin letter that has a distinct lower-case form (`A`, `Ä`, `Š`).
pub fn is_upper_letter(ch: char) -> bool {
    case_tables().to_lower.contains_key(&ch)
}

/// A Latin letter that has a distinct upper-case form (`a`, `ä`, `š`).
pub fn is_lower_letter(ch: char) -> bool {
    case_tables().to_upper.contains_key(&ch)
}

pub fn to_lower(ch: char) -> char {
    case_tables().to_lower.get(&ch).copied().unwrap_or(ch)
}

pub fn to_upper(ch: char) -> char {
    case_tables().to_upper.get(&ch).copied().unwrap_or(ch)
}

/// Lower-case `text` character by character with the simple Latin case table. This is the
/// only case folding the normalizer uses (both for input words and for lexicon lists).
pub fn fold(text: &str) -> String {
    text.chars().map(to_lower).collect()
}

/// Mirror of Python `str.isupper` over the Latin case table: at least one cased letter and no
/// lower-case letter.
pub fn is_upper(text: &str) -> bool {
    let tables = case_tables();
    let mut cased = false;
    for ch in text.chars() {
        if tables.to_upper.contains_key(&ch) {
            return false;
        }
        if tables.to_lower.contains_key(&ch) {
            cased = true;
        }
    }
    cased
}

/// Mirror of Python `str.islower`: at least one cased letter and no upper-case letter.
pub fn is_lower(text: &str) -> bool {
    let tables = case_tables();
    let mut cased = false;
    for ch in text.chars() {
        if tables.to_lower.contains_key(&ch) {
            return false;
        }
        if tables.to_upper.contains_key(&ch) {
            cased = true;
        }
    }
    cased
}

/// Upper-case the first letter or digit of `text` when it is a lower-case Latin letter;
/// anything else (a capital, a digit, a letter without a case pair) leaves `text` unchanged.
pub fn capitalize_first(text: &str) -> String {
    let tables = case_tables();
    for (idx, ch) in text.char_indices() {
        if is_alnum(ch) {
            if let Some(&up) = tables.to_upper.get(&ch) {
                let mut out = String::with_capacity(text.len());
                out.push_str(&text[..idx]);
                out.push(up);
                out.push_str(&text[idx + ch.len_utf8()..]);
                return out;
            }
            return text.to_string();
        }
    }
    text.to_string()
}

/// Split sanitized text (as code points) into tokens. Linear in the length of the text.
pub fn tokenize(text: &[char]) -> Vec<Token> {
    let mut tokens = Vec::new();
    let n = text.len();
    let mut i = 0;
    while i < n {
        let ch = text[i];
        let (kind, j) = if is_ascii_digit(ch) {
            let mut j = i + 1;
            while j < n && is_ascii_digit(text[j]) {
                j += 1;
            }
            (TokenKind::Digit, j)
        } else if is_latin_letter(ch) {
            let mut j = i + 1;
            while j < n && is_latin_letter(text[j]) {
                j += 1;
            }
            (TokenKind::Letter, j)
        } else if ch == ' ' {
            let mut j = i + 1;
            while j < n && text[j] == ' ' {
                j += 1;
            }
            (TokenKind::Space, j)
        } else {
            (TokenKind::Punct, i + 1)
        };
        tokens.push(Token { kind, text: text[i..j].iter().collect(), start: i, end: j });
        i = j;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn case_tables_are_disjoint_and_round_trip() {
        let t = case_tables();
        for (&up, &lo) in &t.to_lower {
            assert_eq!(t.to_upper.get(&lo), Some(&up));
            assert!(!t.to_upper.contains_key(&up), "{up:?} is both upper and lower");
        }
        assert_eq!(fold("ÄÖÜ Straße ŠŽ"), "äöü straße šž");
        assert!(is_upper("RTX"));
        assert!(!is_upper("Rtx"));
        assert!(!is_upper("123"));
        assert!(is_lower("abc"));
        assert_eq!(capitalize_first("über"), "Über");
        assert_eq!(capitalize_first("1st"), "1st");
        assert_eq!(capitalize_first("\"quote"), "\"Quote");
        assert_eq!(capitalize_first("ßtraße"), "ßtraße");
    }

    #[test]
    fn tokenizer_splits_letters_from_digits() {
        let chars: Vec<char> = "RTX3080 x, 5".chars().collect();
        let kinds: Vec<TokenKind> = tokenize(&chars).iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::Letter,
                TokenKind::Digit,
                TokenKind::Space,
                TokenKind::Letter,
                TokenKind::Punct,
                TokenKind::Space,
                TokenKind::Digit
            ]
        );
    }
}

//! Stage 1: sanitizer (port of `textnorm/sanitizer.py`). Markup and Unicode clean-up before
//! any token is looked at.
//!
//! Everything here is language independent and table driven; the tables are copied verbatim
//! from the reference. Passes, in order:
//!
//! 1. newline normalization (`\r\n`/`\r` -> `\n`), tabs -> spaces;
//! 2. HTML tags removed (`<b>`, `</p>`, `<br/>`);
//! 3. HTML entities decoded (`&amp;`, `&#8217;`, `&#x2019;`);
//! 4. markdown links/images reduced to their text (`[text](url)` -> `text`);
//! 5. markdown line markers removed at line starts (`# `, `- `, `* `, `> `; a marker alone on
//!    its line too, and a Unicode hyphen of the character map counts as `-`);
//! 6. emphasis markers and back-ticks removed (`**`, `__`, word-boundary `*`/`_`);
//! 7. character map: composition of combining sequences (explicit table, no NFC), digits of
//!    other scripts -> ASCII, typographic apostrophes -> `'`, ellipsis -> `...`, Unicode
//!    hyphens -> `-`, NBSP/NNBSP/thin space -> U+00A0 between digits else space, zero-width
//!    characters and soft hyphens removed, emoji and non-Latin letters removed together with
//!    one adjacent space;
//! 8. raw fallback: if no Latin letter, ASCII digit or fraction glyph survived, the original
//!    input is returned unchanged (`raw_fallback = true`);
//! 9. whitespace collapse: each newline and each run of spaces becomes one space, the ends are
//!    trimmed, and the offsets at which input lines started are recorded (`line_starts`).
//!
//! The passes work on `Vec<char>` so that every offset is a code point offset, as in the
//! reference.

use super::classes::FRACTION_GLYPHS;
use super::tokens::{fold, is_alnum, is_ascii_digit, is_latin_letter};

// ---------------------------------------------------------------- tables

/// Combining mark + base letter -> precomposed letter (`_COMPOSE`), as `(mark, "<base><composed> ...")`.
const COMPOSE: &[(char, &str)] = &[
    ('\u{0300}', "AÀ EÈ IÌ OÒ UÙ aà eè iì oò uù"),
    ('\u{0301}', "AÁ EÉ IÍ OÓ UÚ YÝ aá eé ií oó uú yý CĆ cć NŃ nń SŚ sś ZŹ zź LĹ lĺ RŔ rŕ"),
    ('\u{0302}', "AÂ EÊ IÎ OÔ UÛ aâ eê iî oô uû"),
    ('\u{0303}', "AÃ NÑ OÕ aã nñ oõ"),
    ('\u{0308}', "AÄ EË IÏ OÖ UÜ YŸ aä eë iï oö uü yÿ"),
    ('\u{030A}', "AÅ aå"),
    ('\u{0327}', "CÇ cç SŞ sş"),
    ('\u{030C}', "CČ cč SŠ sš ZŽ zž EĚ eě RŘ rř"),
];

fn compose(base: char, mark: char) -> Option<char> {
    for &(m, pairs) in COMPOSE {
        if m != mark {
            continue;
        }
        for item in pairs.split(' ') {
            let mut it = item.chars();
            let (b, c) = (it.next()?, it.next()?);
            if b == base {
                return Some(c);
            }
        }
    }
    None
}

/// First code point of each block of ten decimal digits (Unicode category Nd) outside ASCII.
const ND_BLOCK_STARTS: &[u32] = &[
    0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66,
    0x0DE6, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90,
    0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
    0x104A0, 0x11066, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E950, 0x1FBF0,
];

/// Single-character replacements applied everywhere (`_CHAR_MAP`).
const CHAR_MAP: &[(char, &str)] = &[
    ('\u{2019}', "'"),   // right single quotation mark
    ('\u{02BC}', "'"),   // modifier letter apostrophe
    ('\u{2026}', "..."), // horizontal ellipsis
    ('\u{2010}', "-"),   // hyphen
    ('\u{2011}', "-"),   // non-breaking hyphen
    ('\u{2043}', "-"),   // hyphen bullet
    ('\u{00B4}', "'"),   // acute accent used as apostrophe
    ('\u{2032}', "'"),   // prime
];

fn char_map(ch: char) -> Option<&'static str> {
    CHAR_MAP.iter().find(|(c, _)| *c == ch).map(|(_, s)| *s)
}

/// Group-separator spaces: kept as U+00A0 between two digits, a plain space elsewhere.
const GROUP_SPACES: &[char] = &['\u{00A0}', '\u{2007}', '\u{2008}', '\u{2009}', '\u{202F}'];

/// Removed without touching neighbouring spaces.
const ZERO_WIDTH: &[char] =
    &['\u{00AD}', '\u{180E}', '\u{200B}', '\u{200C}', '\u{200D}', '\u{2060}', '\u{FEFF}'];

/// Named HTML entities the sanitizer understands.
const ENTITIES: &[(&str, &str)] = &[
    ("amp", "&"), ("lt", "<"), ("gt", ">"), ("quot", "\""), ("apos", "'"), ("nbsp", "\u{00A0}"),
    ("hellip", "\u{2026}"), ("mdash", "\u{2014}"), ("ndash", "\u{2013}"), ("rsquo", "\u{2019}"),
    ("lsquo", "\u{2018}"), ("rdquo", "\u{201D}"), ("ldquo", "\u{201C}"), ("bdquo", "\u{201E}"),
    ("laquo", "\u{00AB}"), ("raquo", "\u{00BB}"), ("euro", "\u{20AC}"), ("pound", "\u{00A3}"),
    ("yen", "\u{00A5}"), ("cent", "\u{00A2}"), ("deg", "\u{00B0}"), ("copy", "\u{00A9}"),
    ("reg", "\u{00AE}"), ("trade", "\u{2122}"), ("times", "\u{00D7}"), ("minus", "\u{2212}"),
    ("plusmn", "\u{00B1}"), ("frac12", "\u{00BD}"), ("frac14", "\u{00BC}"), ("frac34", "\u{00BE}"),
    ("sup2", "\u{00B2}"), ("sup3", "\u{00B3}"), ("middot", "\u{00B7}"), ("bull", "\u{2022}"),
    ("sect", "\u{00A7}"), ("para", "\u{00B6}"), ("permil", "\u{2030}"), ("rarr", "\u{2192}"),
    ("larr", "\u{2190}"), ("le", "\u{2264}"), ("ge", "\u{2265}"), ("ne", "\u{2260}"),
    ("auml", "ä"), ("ouml", "ö"), ("uuml", "ü"), ("Auml", "Ä"), ("Ouml", "Ö"), ("Uuml", "Ü"),
    ("szlig", "ß"), ("eacute", "é"), ("egrave", "è"), ("agrave", "à"), ("ccedil", "ç"),
    ("ntilde", "ñ"),
];

const LINE_MARKERS: &[char] = &['-', '*', '+', '>'];

/// HTML tag names that become a newline (`<br>`, block closers).
const BLOCK_TAGS: &[&str] = &["br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"];

/// Inclusive code point ranges of letters of other scripts (removed as "silent" together with
/// one adjacent space). Decimal digits inside these blocks are mapped to ASCII first and never
/// reach this table.
const OTHER_SCRIPT_RANGES: &[(u32, u32)] = &[
    (0x0370, 0x03FF),   // Greek and Coptic
    (0x0400, 0x052F),   // Cyrillic, Cyrillic Supplement
    (0x0530, 0x058F),   // Armenian
    (0x0590, 0x05FF),   // Hebrew
    (0x0600, 0x08FF),   // Arabic, Syriac, Thaana, NKo, Samaritan, Mandaic, Arabic Extended
    (0x0900, 0x0DFF),   // Indic scripts
    (0x0E00, 0x0FFF),   // Thai, Lao, Tibetan
    (0x1000, 0x139F),   // Myanmar, Georgian, Hangul Jamo, Ethiopic
    (0x13A0, 0x1DBF),   // Cherokee, Canadian syllabics, Ogham, Runic, Khmer, Mongolian, ...
    (0x1F00, 0x1FFF),   // Greek Extended
    (0x2C00, 0x2C5F),   // Glagolitic
    (0x2C80, 0x2DFF),   // Coptic, Georgian Supplement, Tifinagh, Ethiopic Extended, Cyrillic Extended-A
    (0x2E80, 0x2FDF),   // CJK radicals
    (0x3040, 0x31FF),   // Hiragana, Katakana, Bopomofo, Hangul compatibility Jamo
    (0x3400, 0x4DBF),   // CJK Extension A
    (0x4E00, 0x9FFF),   // CJK unified ideographs
    (0xA000, 0xA6FF),   // Yi, Lisu, Vai, Cyrillic Extended-B, Bamum
    (0xA800, 0xA82F),   // Syloti Nagri
    (0xA840, 0xABFF),   // Phags-pa, Saurashtra, Kayah Li, Rejang, Javanese, Cham, Tai Viet, Meetei Mayek
    (0xAC00, 0xD7AF),   // Hangul syllables
    (0xF900, 0xFAFF),   // CJK compatibility ideographs
    (0xFB1D, 0xFDFF),   // Hebrew and Arabic presentation forms A
    (0xFE70, 0xFEFC),   // Arabic presentation forms B
    (0xFF21, 0xFFDC),   // full-width Latin letters, half-width Katakana and Hangul
    (0x10000, 0x1EFFF), // supplementary scripts and mathematical alphanumerics (emoji excluded above)
    (0x20000, 0x3FFFF), // CJK Extensions B and later
];

// ---------------------------------------------------------------- character classes

/// Emoji, pictographs, dingbats, variation selectors and emoji modifiers.
fn is_emoji_like(o: u32) -> bool {
    (0x1F000..=0x1FAFF).contains(&o)
        || (0x2600..=0x26FF).contains(&o)
        || (0x2700..=0x27BF).contains(&o)
        || (0x2B00..=0x2BFF).contains(&o)
        || (0xFE00..=0xFE0F).contains(&o)
        || (0xE0000..=0xE007F).contains(&o)
        || o == 0x20E3
}

fn is_combining(o: u32) -> bool {
    (0x0300..=0x036F).contains(&o)
}

fn other_script_digit(ch: char) -> Option<char> {
    let o = ch as u32;
    if o < ND_BLOCK_STARTS[0] {
        return None;
    }
    for &start in ND_BLOCK_STARTS {
        if start <= o && o < start + 10 {
            return char::from_u32('0' as u32 + (o - start));
        }
    }
    None
}

/// A character removed together with one adjacent space: emoji or a letter of another script
/// (a code point of `OTHER_SCRIPT_RANGES` that is not a decimal digit).
fn is_silent(ch: char) -> bool {
    let o = ch as u32;
    if is_emoji_like(o) {
        return true;
    }
    if o < 0x370 || is_latin_letter(ch) {
        return false;
    }
    if other_script_digit(ch).is_some() {
        return false;
    }
    OTHER_SCRIPT_RANGES.iter().any(|&(lo, hi)| lo <= o && o <= hi)
}

fn is_zero_width(ch: char) -> bool {
    ZERO_WIDTH.contains(&ch)
}

// ---------------------------------------------------------------- passes

fn normalize_newlines(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    let n = text.len();
    let mut i = 0;
    while i < n {
        let ch = text[i];
        if ch == '\r' {
            out.push('\n');
            if i + 1 < n && text[i + 1] == '\n' {
                i += 1;
            }
        } else if ch == '\t' || ch == '\u{0B}' || ch == '\u{0C}' {
            out.push(' ');
        } else {
            out.push(ch);
        }
        i += 1;
    }
    out
}

/// Remove `<tag ...>` and `</tag>`; `<br>` and block closers become a newline.
fn strip_tags(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    let n = text.len();
    let mut i = 0;
    while i < n {
        let ch = text[i];
        if ch == '<' && i + 1 < n && (text[i + 1] == '/' || is_latin_letter(text[i + 1])) {
            let mut j = i + 1;
            while j < n && text[j] != '>' && text[j] != '\n' && j - i < 200 {
                j += 1;
            }
            if j < n && text[j] == '>' {
                let mut name_start = i + 1;
                if text[name_start] == '/' {
                    name_start += 1;
                }
                let mut k = name_start;
                while k < j && is_latin_letter(text[k]) {
                    k += 1;
                }
                let name: String = text[name_start..k].iter().collect();
                let name = fold(&name);
                if BLOCK_TAGS.contains(&name.as_str()) {
                    out.push('\n');
                }
                i = j + 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn decode_entities(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    let n = text.len();
    let mut i = 0;
    while i < n {
        let ch = text[i];
        if ch == '&' {
            let mut j = i + 1;
            while j < n && j - i <= 10 && (is_alnum(text[j]) || text[j] == '#') {
                j += 1;
            }
            if j < n && text[j] == ';' && j > i + 1 {
                let body: String = text[i + 1..j].iter().collect();
                let decoded: Option<String> = if let Some(hex) = body.strip_prefix("#x").or_else(|| body.strip_prefix("#X")) {
                    if !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit()) {
                        u32::from_str_radix(hex, 16).ok().and_then(codepoint).map(String::from)
                    } else {
                        None
                    }
                } else if let Some(dec) = body.strip_prefix('#') {
                    if !dec.is_empty() && dec.chars().all(is_ascii_digit) {
                        dec.parse::<u32>().ok().and_then(codepoint).map(String::from)
                    } else {
                        None
                    }
                } else {
                    ENTITIES.iter().find(|(name, _)| *name == body).map(|(_, v)| v.to_string())
                };
                if let Some(d) = decoded {
                    out.extend(d.chars());
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn codepoint(value: u32) -> Option<char> {
    if value > 0 && value <= 0x10FFFF && !(0xD800..=0xDFFF).contains(&value) {
        char::from_u32(value)
    } else {
        None
    }
}

/// `nxt[i]` = smallest `j >= i` with `text[j]` equal to `stop` or a newline, else `text.len()`.
/// One backward pass; keeps the link reduction linear.
fn next_positions(text: &[char], stop: char) -> Vec<usize> {
    let n = text.len();
    let mut nxt = vec![n; n + 1];
    for i in (0..n).rev() {
        nxt[i] = if text[i] == stop || text[i] == '\n' { i } else { nxt[i + 1] };
    }
    nxt
}

/// `[text](url)` -> `text`; `![alt](url)` -> `alt`.
fn reduce_links(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    let n = text.len();
    let next_close = next_positions(text, ']');
    let next_paren = next_positions(text, ')');
    let mut i = 0;
    while i < n {
        let ch = text[i];
        if ch == '[' || (ch == '!' && i + 1 < n && text[i + 1] == '[') {
            let open_at = if ch == '[' { i } else { i + 1 };
            let j = next_close[open_at + 1];
            if j < n && text[j] == ']' && j + 1 < n && text[j + 1] == '(' {
                let k = next_paren[j + 2];
                if k < n && text[k] == ')' {
                    out.extend_from_slice(&text[open_at + 1..j]);
                    i = k + 1;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Remove list/heading/quote markers at the start of every line. Applied until the line no
/// longer changes, so that the pass is a fixed point (`- - 4` -> `4` in one call).
fn strip_line_markers(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    for (line_no, line) in text.split(|&c| c == '\n').enumerate() {
        if line_no > 0 {
            out.push('\n');
        }
        let mut line = line.to_vec();
        loop {
            let stripped = strip_one_line_marker(&line);
            if stripped == line {
                break;
            }
            line = stripped;
        }
        out.extend_from_slice(&line);
    }
    out
}

fn strip_one_line_marker(line: &[char]) -> Vec<char> {
    let n = line.len();
    let mut i = 0;
    while i < n && line[i] == ' ' {
        i += 1;
    }
    let lead = &line[..i];
    let rest = &line[i..];
    if rest.first() == Some(&'#') {
        let mut j = 0;
        while j < rest.len() && rest[j] == '#' && j < 6 {
            j += 1;
        }
        // `# text` or a heading marker alone on its line (`#` followed by a line break)
        if j == rest.len() || rest[j] == ' ' {
            let mut out = lead.to_vec();
            if j + 1 < rest.len() {
                out.extend_from_slice(&rest[j + 1..]);
            }
            return out;
        }
        return line.to_vec();
    }
    if let Some(&first) = rest.first() {
        // a Unicode hyphen of the character map counts as `-`
        let marker: Vec<char> = match char_map(first) {
            Some(mapped) => mapped.chars().collect(),
            None => vec![first],
        };
        if marker.len() == 1 && LINE_MARKERS.contains(&marker[0]) && (rest.len() == 1 || rest[1] == ' ') {
            let mut out = lead.to_vec();
            if rest.len() > 2 {
                out.extend_from_slice(&rest[2..]);
            }
            return out;
        }
    }
    line.to_vec()
}

fn strip_emphasis(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len());
    let n = text.len();
    let mut i = 0;
    while i < n {
        let ch = text[i];
        if ch == '`' {
            i += 1;
            continue;
        }
        if ch == '*' || ch == '_' {
            if i + 1 < n && text[i + 1] == ch {
                i += 2;
                continue;
            }
            let prev_alnum = i > 0 && is_word_char(text[i - 1]);
            let next_alnum = i + 1 < n && is_word_char(text[i + 1]);
            if prev_alnum != next_alnum {
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn is_word_char(ch: char) -> bool {
    is_ascii_digit(ch) || is_latin_letter(ch)
}

/// Pass 7: the character map (see the module docs).
fn map_characters(chars: &[char]) -> Vec<char> {
    let n = chars.len();
    let mut out: Vec<char> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let ch = chars[i];
        let o = ch as u32;
        if is_combining(o) {
            if let Some(&last) = out.last() {
                if let Some(composed) = compose(last, ch) {
                    *out.last_mut().expect("non-empty") = composed;
                }
            }
            i += 1;
            continue;
        }
        if is_zero_width(ch) {
            i += 1;
            continue;
        }
        if is_silent(ch) {
            // Remove the whole silent run together with one adjacent space (the previous one
            // when present, otherwise the following one).
            let mut j = i + 1;
            while j < n && (is_silent(chars[j]) || is_combining(chars[j] as u32) || is_zero_width(chars[j])) {
                j += 1;
            }
            if out.last() == Some(&' ') {
                out.pop();
            } else if j < n && chars[j] == ' ' {
                j += 1;
            }
            i = j;
            continue;
        }
        if let Some(digit) = other_script_digit(ch) {
            out.push(digit);
            i += 1;
            continue;
        }
        if let Some(mapped) = char_map(ch) {
            out.extend(mapped.chars());
            i += 1;
            continue;
        }
        if GROUP_SPACES.contains(&ch) {
            let prev_digit = out.last().is_some_and(|&c| is_ascii_digit(c));
            let next_digit = i + 1 < n && is_ascii_digit(chars[i + 1]);
            out.push(if prev_digit && next_digit { '\u{00A0}' } else { ' ' });
            i += 1;
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Something the scanner can turn into words survived: a Latin letter, an ASCII digit or a
/// fraction glyph (`½` alone is read as a fraction).
fn is_speakable(text: &[char]) -> bool {
    text.iter().any(|&ch| is_ascii_digit(ch) || is_latin_letter(ch) || FRACTION_GLYPHS.contains(&ch))
}

// ---------------------------------------------------------------- result

/// Output of [`sanitize`]. `text` is single-line with single spaces and trimmed ends (as code
/// points). `line_starts` holds the offsets in `text` at which an input line began (always
/// includes 0 when the text is non-empty). `raw_fallback` is true when nothing speakable
/// survived; the caller then returns the untouched input (`text` holds the input then).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sanitized {
    pub text: Vec<char>,
    pub line_starts: Vec<usize>,
    pub raw_fallback: bool,
}

pub fn sanitize(text: &str) -> Sanitized {
    let input: Vec<char> = text.chars().collect();
    let work = normalize_newlines(&input);
    let work = strip_tags(&work);
    let work = decode_entities(&work);
    let work = reduce_links(&work);
    let work = strip_line_markers(&work);
    let work = strip_emphasis(&work);
    let work = map_characters(&work);
    if !is_speakable(&work) {
        return Sanitized { text: input, line_starts: vec![0], raw_fallback: true };
    }
    collapse_whitespace(&work)
}

fn collapse_whitespace(text: &[char]) -> Sanitized {
    let mut out: Vec<char> = Vec::with_capacity(text.len());
    let mut line_starts = Vec::new();
    let mut pending_space = false;
    let mut at_line_start = true;
    for &ch in text {
        if ch == '\n' {
            pending_space = true;
            at_line_start = true;
            continue;
        }
        if ch == ' ' {
            pending_space = true;
            continue;
        }
        if pending_space && !out.is_empty() {
            out.push(' ');
        }
        pending_space = false;
        if at_line_start {
            line_starts.push(out.len());
            at_line_start = false;
        }
        out.push(ch);
    }
    Sanitized { text: out, line_starts, raw_fallback: false }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(text: &str) -> String {
        sanitize(text).text.iter().collect()
    }

    #[test]
    fn passes_match_reference_examples() {
        assert_eq!(s("<p>Hello <b>world</b></p>"), "Hello world");
        assert_eq!(s("a &amp; b &#x2019;s &#8217;s"), "a & b 's 's");
        assert_eq!(s("see [the site](http://x.y) now"), "see the site now");
        assert_eq!(s("- - 4"), "4");
        assert_eq!(s("#\n4"), "4");
        assert_eq!(s("\u{2011} 6"), "6");
        assert_eq!(s("**bold** and _it_ and x_y"), "bold and it and x_y");
        assert_eq!(s("caf\u{65}\u{301}"), "café");
        assert_eq!(s("1\u{00A0}000 and a\u{00A0}b"), "1\u{00A0}000 and a b");
        assert_eq!(s("hi \u{1F600} there"), "hi there");
        assert_eq!(s("мир 5"), "5");
        assert_eq!(s("\u{0663} apples"), "3 apples");
        assert_eq!(s("wait\u{2026} ok"), "wait... ok");
        let r = sanitize("😀");
        assert!(r.raw_fallback);
        assert_eq!(r.text.iter().collect::<String>(), "😀");
        let r = sanitize("  a\n\nb  c\r\nd");
        assert_eq!(r.text.iter().collect::<String>(), "a b c d");
        assert_eq!(r.line_starts, vec![0, 2, 6]);
    }
}

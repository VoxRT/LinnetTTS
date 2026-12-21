//! Invariants of the text normalizer (mirror of `tests/textnorm/test_invariants.py`), checked
//! on every golden input and on a seeded structured fuzz set:
//!
//! 1. no ASCII digit in the output (unless `allow_digits_passthrough`);
//! 2. non-empty output for an input that contains a letter or a digit;
//! 3. idempotence: `N(N(x)) == N(x)`;
//! 4. sentence-final punctuation of the input is preserved;
//! 5. near-linear time: no super-linear growth on inputs that once triggered quadratic paths
//!    (10 kB must take less than 2.5 times the time of 5 kB; a quadratic path shows a ratio
//!    near 4).
//!
//! Plus the public API contract. The fuzz generator uses the same token lists as the Python
//! test but its own small PRNG, so the two fuzz sets differ; both exercise the same shapes.
//!
//! While a language module is still a stub, every per-language test reports PENDING through
//! `pending_language_stub` and asserts the stub error; nothing is skipped silently.

use std::path::{Path, PathBuf};
use std::time::Instant;

use linnet_tts::textnorm::{available_languages, normalize, Normalizer, TextNormError, TEXTNORM_VERSION};

#[derive(serde::Deserialize)]
struct Vector {
    input: String,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repository root")
}

fn golden_inputs(lang: &str) -> Vec<String> {
    let path = repo_root().join("tests/textnorm").join(format!("{lang}.jsonl"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str::<Vector>(line).expect("golden vector").input)
        .collect()
}

const FUZZ_TOKENS: &[&str] = &[
    "0", "1", "2", "5", "10", "12", "19", "21", "100", "250", "1000", "1999", "2026", "12345", "3.5", "0.75",
    "1,5", "1.000", "10,000", "1/2", "3/4", "24/7", "4x4", "1920x1080", "5%", "100%", "$5", "€10", "£3.50",
    "5€", "USD 20", "10 km", "5kg", "3 h", "20 °C", "1st", "2nd", "3rd", "4th", "1.", "15.", "3.", "No. 5",
    "Nr. 7", "v2", "v1.0.3", "iOS 17", "10:30", "9:05", "15.30 Uhr", "4pm", "8 am", "1:45:00", "2024-05-17",
    "5/6/2024", "17.05.2024", "May 5", "5. Mai", "5 May 2024", "June 2021", "1990s", "'90s", "80er", "1980er",
    "+49 30 1234567", "+1 (555) 123-4567", "0170 1234567", "555-1234", "Tel. 030 123456", "x", "to", "bis",
    "from", "von", "between", "zwischen", "and", "und", "the", "der", "die", "A", "I", "um", "am", "in", "im",
    "zum", "COVID-19", "B2B", "MP3", "RTX3080", "A4", "3D", "a@b.com", "www.example.com",
    "https://example.com/x", "5-10", "10–20", "5 - 3 = 2", "2 + 2", "−5", "-3", "½", "2½", "m²", "x³", "§ 5",
    "#1", "&", "@", "...", "…", ":", ";", "(", ")", "\"", "apples", "Leute", "Hello", "Hallo", "world", "Welt",
    "ok", "Es", "The", "Die", "Äpfel", "café", " ", "\n", "😀", "мир", "é",
];
const FUZZ_SEPARATORS: &[&str] = &[" ", " ", " ", " ", " ", " ", " ", " ", "", ", ", ". ", "\n"];
const FUZZ_FINALS: &[&str] = &["", ".", "!", "?", "...", " "];

/// Shapes that used to take quadratic time, as (repeated unit, tail).
const PATHOLOGICAL_INPUTS: &[(&str, &str, &str)] = &[
    ("space_row", "5 ", ""),
    ("comma_row", "1,", ""),
    ("ones_row", "1 ", ""),
    ("hyphen_row", "1 - ", "1"),
    ("plus_row", "1 + ", "1"),
    ("dot_row", "5. ", ""),
    ("enum_lines", "1. a\n", ""),
    ("letter_digit_lines", "x 5\n", ""),
    ("leading_space_row", " 5", ""),
];
const PATHOLOGICAL_KB: (usize, usize) = (5, 10);
const SCALING_RATIO_BOUND: f64 = 2.5;
const TIMING_REPEATS: usize = 3;

/// Small deterministic PRNG (xorshift64*) so the fuzz set is the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len())]
    }
}

fn fuzz_inputs() -> Vec<String> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ 1234);
    let mut out = Vec::new();
    for _ in 0..120 {
        let n = 1 + rng.below(7);
        let mut text = String::new();
        for k in 0..n {
            if k > 0 {
                text.push_str(rng.pick(FUZZ_SEPARATORS));
            }
            text.push_str(rng.pick(FUZZ_TOKENS));
        }
        text.push_str(rng.pick(FUZZ_FINALS));
        out.push(text);
    }
    out
}

fn inputs(lang: &str) -> Vec<String> {
    let mut all = golden_inputs(lang);
    all.extend(fuzz_inputs());
    all
}

fn has_digit(text: &str) -> bool {
    text.chars().any(|c| c.is_ascii_digit())
}

fn has_letter_or_digit(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn pathological_text(unit: &str, tail: &str, kb: usize) -> String {
    let count = kb * 1024 / unit.len();
    let mut text = unit.repeat(count);
    text.push_str(tail);
    text
}

/// Best of `TIMING_REPEATS` wall-clock runs after one warm-up, with the output.
fn best_seconds(norm: &Normalizer, text: &str) -> (f64, String) {
    let out = norm.normalize(text, false);
    let mut best = f64::INFINITY;
    for _ in 0..TIMING_REPEATS {
        let t0 = Instant::now();
        norm.normalize(text, false);
        best = best.min(t0.elapsed().as_secs_f64());
    }
    (best, out)
}

/// The language module is not ported yet: say so loudly and return `None`.
fn normalizer_or_pending(lang: &str, what: &str) -> Option<Normalizer> {
    match Normalizer::new(lang) {
        Ok(norm) => Some(norm),
        Err(err) => {
            assert!(matches!(err, TextNormError::NotImplemented(code) if code == lang), "{lang}: unexpected error {err}");
            eprintln!("PENDING: textnorm language {lang:?} is a stub; invariant {what:?} not checked ({err})");
            None
        }
    }
}

#[test]
fn textnorm_api_contract() {
    assert_eq!(TEXTNORM_VERSION, "1");
    assert_eq!(available_languages(), &["de", "en"]);
    assert!(matches!(normalize("5", "xx", false), Err(TextNormError::UnknownLanguage { .. })));
    assert!(matches!(Normalizer::new("tlh"), Err(TextNormError::UnknownLanguage { .. })));
    // BCP-47 tags are reduced to the primary subtag (also while the modules are stubs)
    for (tag, code) in [("en-US", "en"), ("de_AT", "de")] {
        match Normalizer::new(tag) {
            Ok(norm) => {
                assert_eq!(norm.code(), code);
                assert_eq!(norm.version(), TEXTNORM_VERSION);
            }
            Err(TextNormError::NotImplemented(c)) => assert_eq!(c, code),
            Err(err) => panic!("{tag}: {err}"),
        }
    }
}

#[test]
fn textnorm_no_digits_in_output() {
    for lang in available_languages() {
        let Some(norm) = normalizer_or_pending(lang, "no digits") else { continue };
        for text in inputs(lang) {
            let out = norm.normalize(&text, false);
            if has_digit(&out) {
                // the raw fallback returns the input untouched only when nothing speakable exists
                assert!(
                    !out.chars().any(char::is_alphanumeric) || (out == text && !has_letter_or_digit(&text)),
                    "{lang}: {text:?} -> {out:?}"
                );
            }
        }
    }
}

#[test]
fn textnorm_non_empty_output() {
    for lang in available_languages() {
        let Some(norm) = normalizer_or_pending(lang, "non-empty") else { continue };
        for text in inputs(lang) {
            let out = norm.normalize(&text, false);
            if has_letter_or_digit(&text) {
                assert!(!out.trim().is_empty(), "{lang}: {text:?}");
            }
        }
    }
}

#[test]
fn textnorm_idempotence() {
    for lang in available_languages() {
        let Some(norm) = normalizer_or_pending(lang, "idempotence") else { continue };
        for text in inputs(lang) {
            let once = norm.normalize(&text, false);
            let twice = norm.normalize(&once, false);
            assert_eq!(twice, once, "{lang}: {text:?} -> {once:?} -> {twice:?}");
        }
    }
}

#[test]
fn textnorm_sentence_final_punctuation_preserved() {
    for lang in available_languages() {
        let Some(norm) = normalizer_or_pending(lang, "final punctuation") else { continue };
        for input in golden_inputs(lang) {
            let text = input.trim_end();
            let Some(last) = text.chars().last() else { continue };
            if matches!(last, '.' | '!' | '?') && !text.ends_with("...") {
                let out = norm.normalize(&input, false);
                assert!(out.ends_with(last), "{lang}: {input:?} -> {out:?}");
            }
        }
    }
}

#[test]
fn textnorm_passthrough_flag_keeps_output_speakable() {
    for lang in available_languages() {
        let Some(norm) = normalizer_or_pending(lang, "passthrough") else { continue };
        for text in inputs(lang).into_iter().take(40) {
            let out = norm.normalize(&text, true);
            if has_letter_or_digit(&text) {
                assert!(!out.trim().is_empty(), "{lang}: {text:?}");
            }
        }
    }
}

#[test]
fn textnorm_pathological_inputs_stay_fast() {
    for lang in available_languages() {
        let Some(norm) = normalizer_or_pending(lang, "scaling") else { continue };
        for (name, unit, tail) in PATHOLOGICAL_INPUTS {
            let (small, out_small) = best_seconds(&norm, &pathological_text(unit, tail, PATHOLOGICAL_KB.0));
            let (large, out_large) = best_seconds(&norm, &pathological_text(unit, tail, PATHOLOGICAL_KB.1));
            assert!(!has_digit(&out_small) && !has_digit(&out_large), "{lang}/{name}: digits left");
            let ratio = if small > 0.0 { large / small } else { 1.0 };
            assert!(
                ratio < SCALING_RATIO_BOUND,
                "{lang}/{name}: {:.0} ms -> {:.0} ms (x{ratio:.2})",
                small * 1000.0,
                large * 1000.0
            );
        }
    }
}

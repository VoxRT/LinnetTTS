//! Rule-based text normalization (port of the Python reference package
//! `python/linnet_tts_torch/textnorm/`).
//!
//! Pipeline: [`sanitizer::sanitize`] -> [`tokens::tokenize`] -> [`scanner::SpanFinder`] (+
//! language hooks) -> [`ranges::combine_ranges`] -> language [`lang::Verbalizer`] ->
//! [`reassembly::assemble`]. Every stage mirrors the reference function by function; the golden
//! vectors in `tests/textnorm/` are the shared contract and both implementations must produce
//! the same bytes for every one of them. See `README.md` in this directory.
//!
//! ```no_run
//! use linnet_tts::textnorm::normalize;
//!
//! let spoken = normalize("The coffee costs $3.50.", "en", false)?;
//! assert_eq!(spoken, "The coffee costs three dollars and fifty cents.");
//! # Ok::<(), linnet_tts::textnorm::TextNormError>(())
//! ```

pub mod classes;
pub mod data;
pub mod lang;
pub mod ranges;
pub mod reassembly;
pub mod sanitizer;
pub mod scanner;
pub mod tokens;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use classes::{Digits, Record};
use lang::{LanguageModule, SpanContext};
use scanner::SpanFinder;
use tokens::is_ascii_digit;

pub use lang::available_languages;

/// Contract version shared with the Python reference. Bump when the output of the normalizer
/// changes for any golden vector.
pub const TEXTNORM_VERSION: &str = "1";

/// Errors of the text normalizer. Normalizing text itself never fails; only building a
/// language can.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextNormError {
    /// The language code is not registered (`ValueError` in the reference).
    UnknownLanguage { code: String, available: &'static [&'static str] },
    /// The language is registered but its module is not ported yet (`NotImplementedError`).
    NotImplemented(&'static str),
    /// The embedded tables could not be parsed or disagree with the schema.
    Data(String),
}

impl fmt::Display for TextNormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TextNormError::UnknownLanguage { code, available } => {
                write!(f, "unknown text normalizer language {code:?}; available: {}", available.join(", "))
            }
            TextNormError::NotImplemented(code) => write!(f, "text normalizer language {code:?} is not implemented yet"),
            TextNormError::Data(msg) => write!(f, "text normalizer data: {msg}"),
        }
    }
}

impl std::error::Error for TextNormError {}

/// Text normalizer bound to one language. Builds the language module once; `Send + Sync`, so
/// one instance may serve several threads (every call runs on private state).
pub struct Normalizer {
    lang: LanguageModule,
    finder: SpanFinder,
}

impl fmt::Debug for Normalizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Normalizer").field("code", &self.lang.code).finish_non_exhaustive()
    }
}

impl Normalizer {
    /// Build the normalizer for `lang` (`"en"`, `"de"`; a BCP-47 tag is reduced to its primary
    /// subtag).
    pub fn new(lang: &str) -> Result<Self, TextNormError> {
        let lang = lang::get_language(lang)?;
        let finder = SpanFinder::new(&lang.patterns, &lang.lexicon);
        Ok(Normalizer { lang, finder })
    }

    /// Build a normalizer around an already constructed language module (a language under
    /// development, or one with replaced hooks/verbalizer in a test).
    pub fn from_module(lang: LanguageModule) -> Self {
        let finder = SpanFinder::new(&lang.patterns, &lang.lexicon);
        Normalizer { lang, finder }
    }

    /// The resolved language code (`"en"` for `"en-US"`).
    pub fn code(&self) -> &'static str {
        self.lang.code
    }

    /// [`TEXTNORM_VERSION`].
    pub fn version(&self) -> &'static str {
        TEXTNORM_VERSION
    }

    /// The language module this normalizer is bound to.
    pub fn language(&self) -> &LanguageModule {
        &self.lang
    }

    /// Return `text` with every non-standard word verbalized.
    ///
    /// With `allow_digits_passthrough == false` any digit run the rules did not cover is read
    /// digit by digit as a last resort, so the output never contains `0-9`.
    pub fn normalize(&self, text: &str, allow_digits_passthrough: bool) -> String {
        let sanitized = sanitizer::sanitize(text);
        if sanitized.raw_fallback {
            return text.to_string();
        }
        let tokens = tokens::tokenize(&sanitized.text);
        let spans = self.finder.find(self.lang.hooks.as_ref(), &sanitized.text, &tokens, &sanitized.line_starts);
        let spans = ranges::combine_ranges(&tokens, spans, &self.lang);
        let rendered: Vec<String> = spans.iter().map(|sp| self.render(&sp.record, &sp.ctx)).collect();
        let mut out = reassembly::assemble(&sanitized.text, &tokens, &spans, &rendered, &self.lang, &sanitized.line_starts);
        if !allow_digits_passthrough && has_digit(&out) {
            out = self.read_leftover_digits(&out);
        }
        out
    }

    /// Dispatch one typed record to the verbalizer.
    pub fn render(&self, record: &Record, ctx: &SpanContext) -> String {
        let v = self.lang.verbalizer.as_ref();
        match record {
            Record::Range(r) => {
                let left = self.render(&r.left, ctx);
                let mut end_ctx = ctx.clone();
                end_ctx.range_end = true;
                let right = self.render(&r.right, &end_ctx);
                v.range_join(&left, &right, r, ctx)
            }
            Record::Cardinal(r) => v.cardinal(r, ctx),
            Record::Ordinal(r) => v.ordinal(r, ctx),
            Record::Decimal(r) => v.decimal(r, ctx),
            Record::Year(r) => v.year(r, ctx),
            Record::Digits(r) => v.digits(r, ctx),
            Record::Percent(r) => v.percent(r, ctx),
            Record::Money(r) => v.money(r, ctx),
            Record::Measure(r) => v.measure(r, ctx),
            Record::Date(r) => v.date(r, ctx),
            Record::Time(r) => v.time(r, ctx),
            Record::Score(r) => v.score(r, ctx),
            Record::Telephone(r) => v.telephone(r, ctx),
            Record::Version(r) => v.version(r, ctx),
            Record::Identifier(r) => v.identifier(r, ctx),
            Record::Suffixed(r) => v.with_suffix(r, ctx),
            Record::FractionGlyph(r) => v.fraction_glyph(r, ctx),
            Record::Symbol(r) => v.symbol(r, ctx),
            Record::Electronic(r) => v.electronic(r, ctx),
            Record::NumberChain(r) => v.number_chain(r, ctx),
        }
    }

    /// Safety net for invariant 1: any digit run still present is read digit by digit.
    fn read_leftover_digits(&self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let n = chars.len();
        let mut i = 0;
        while i < n {
            if is_ascii_digit(chars[i]) {
                let mut j = i;
                while j < n && is_ascii_digit(chars[j]) {
                    j += 1;
                }
                let digits: String = chars[i..j].iter().collect();
                let words = self.lang.verbalizer.digits(&Digits { digits }, &SpanContext::default());
                if out.chars().last().is_some_and(|last| !matches!(last, ' ' | '(' | '"')) {
                    out.push(' ');
                }
                out.push_str(&words);
                if j < n && !matches!(chars[j], ' ' | '.' | ',' | ';' | ':' | '!' | '?' | ')') {
                    out.push(' ');
                }
                i = j;
            } else {
                out.push(chars[i]);
                i += 1;
            }
        }
        out
    }
}

fn has_digit(text: &str) -> bool {
    text.chars().any(is_ascii_digit)
}

fn cache() -> &'static Mutex<HashMap<&'static str, Arc<Normalizer>>> {
    static CACHE: OnceLock<Mutex<HashMap<&'static str, Arc<Normalizer>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Normalize `text` for language `lang` (`"en"`, `"de"`; BCP-47 tags are reduced to their
/// primary subtag). Normalizers are built once per language and cached for the process.
pub fn normalize(text: &str, lang: &str, allow_digits_passthrough: bool) -> Result<String, TextNormError> {
    let code = lang::resolve_language_code(lang)?;
    let norm = {
        let mut cache = cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        match cache.get(code) {
            Some(norm) => Arc::clone(norm),
            None => {
                let norm = Arc::new(Normalizer::new(code)?);
                cache.insert(code, Arc::clone(&norm));
                norm
            }
        }
    };
    Ok(norm.normalize(text, allow_digits_passthrough))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_contract() {
        assert_eq!(TEXTNORM_VERSION, "1");
        assert_eq!(available_languages(), &["de", "en"]);
        assert!(matches!(normalize("5", "xx", false), Err(TextNormError::UnknownLanguage { .. })));
        assert!(matches!(Normalizer::new("tlh"), Err(TextNormError::UnknownLanguage { .. })));
        assert_eq!(lang::resolve_language_code("en-US"), Ok("en"));
        assert_eq!(lang::resolve_language_code("de_AT"), Ok("de"));
        assert_eq!(lang::resolve_language_code("EN"), Ok("en"));
    }

    #[test]
    fn normalizer_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Normalizer>();
    }
}

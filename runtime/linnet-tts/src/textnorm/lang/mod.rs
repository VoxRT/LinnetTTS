//! Language interface of the text normalizer (port of `textnorm/lang/base.py` and the registry
//! in `textnorm/lang/__init__.py`).
//!
//! A language contributes exactly three things:
//!
//! * **tables** - `data/<code>/patterns.json` and `data/<code>/lexicon.json` ([`Patterns`],
//!   [`Lexicon`]; schema in `data/schema.md`);
//! * a [`Verbalizer`] - code that turns typed records into words;
//! * [`LangHooks`] - a fixed set of context decisions the scanner cannot express as data.
//!
//! The core never branches on the language code: every language-specific choice goes through
//! one of these three channels. [`LanguageModule`] bundles them.
//!
//! All verbalizer methods receive the record and a [`SpanContext`] and return the words for the
//! span **without** any surrounding punctuation or spaces; the core splices them back. The
//! returned text must contain no ASCII digits and must be a fixed point of the normalizer.
//!
//! Porting rule for a language module: one Rust method per Python method, same name, same
//! order of checks; where the Python method reads `self.lexicon[...]`, read the typed field of
//! [`Lexicon`] or a struct deserialized with [`Lexicon::extra_as`]. The default method bodies
//! below are the reference defaults line by line; override them only where the Python class
//! overrides them.

pub mod de;
pub mod en;

use std::sync::Arc;

use super::classes::{
    Cardinal, Case, Cls, Date, Decimal, Digits, DotDecision, Electronic, ElectronicPartKind,
    FractionGlyph, Guard, Identifier, Measure, Money, Num, NumberChain, Ordinal, Percent, Range, Score,
    Sign, Suffix, Suffixed, Symbol, Telephone, Time, Version, Year,
};
use super::data::{CountryCodeReading, Lexicon, Patterns};
use super::tokens::fold;
use super::TextNormError;

/// What a verbalizer or hook may look at around a span.
///
/// * `left`         up to two words before the span, nearest first, taken from a window of
///   `scanner::LEFT_WINDOW` tokens. A word is a run of letters with an attached trailing `.`
///   when present (`"Nr."`, `"der"`), or a stand-alone symbol token (`"#"`). Separators
///   (`, ; :` quotes, brackets, dashes) and digit runs are skipped.
/// * `right`        the first `scanner::RIGHT_WORDS` (three) whitespace-delimited chunks of
///   the sanitized text after the span on the same input line, leading spaces removed; `""`
///   at the end of the input or line.
/// * `range_end`    true while the right end of a `Range` is rendered.
/// * `line_start`   true when the span begins a line of the original input.
/// * `n_enum_lines` number of input lines that begin with `<digits>.`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpanContext {
    pub left: Vec<String>,
    pub right: String,
    pub line_start: bool,
    pub n_enum_lines: usize,
    pub range_end: bool,
}

impl SpanContext {
    /// `left[index]` or `""`.
    pub fn left_word(&self, index: usize) -> &str {
        self.left.get(index).map(String::as_str).unwrap_or("")
    }
}

/// Context for [`LangHooks::dot_after_number`]: `line_start` is true when the number is the
/// first token of an input line; `n_enum_lines` counts input lines starting with `<digits>.`;
/// `enumerator_min_lines` is the language's threshold from `patterns.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DotContext {
    pub line_start: bool,
    pub n_enum_lines: usize,
    pub enumerator_min_lines: usize,
}

/// Renders typed records into words. One implementation per language.
///
/// Methods without a default body must be implemented; the others have language-neutral
/// defaults (the reference defaults, parameterised by the lexicon) that may be overridden.
/// Every method returns the span text only (no leading/trailing spaces, no punctuation that
/// was outside the span).
pub trait Verbalizer: Send + Sync {
    /// The language's `lexicon.json` (the `self.lexicon` of the reference).
    fn lexicon(&self) -> &Lexicon;
    /// The language's `patterns.json` (the `self.patterns` of the reference).
    fn patterns(&self) -> &Patterns;

    // -- numbers -----------------------------------------------------------------------------

    /// `Cardinal{value: Num, one_form, forced}` -> words. Must honour `value.sign`,
    /// `value.scale_exp` (`3 Mio.` -> `drei Millionen`) and `one_form` (the
    /// `LangHooks::one_form` answer for an exact 1); `value.grouped` is informational.
    fn cardinal(&self, rec: &Cardinal, ctx: &SpanContext) -> String;

    /// `Ordinal{value, case, date_day, suffix}` -> words (`1st` -> `first`, `2.` + dative ->
    /// `zweiten`). `date_day` selects the day-of-date ending column.
    fn ordinal(&self, rec: &Ordinal, ctx: &SpanContext) -> String;

    /// `Decimal{value}` with `value.frac` set -> words (`3.14` -> `three point one four`).
    /// `value.digits == ""` means a leading separator (`.5`).
    fn decimal(&self, rec: &Decimal, ctx: &SpanContext) -> String;

    /// `Year{value}` -> the language's year reading (`1999` -> `nineteen ninety nine`).
    fn year(&self, rec: &Year, ctx: &SpanContext) -> String;

    /// `Digits{digits}` -> one word per digit (`007` -> `zero zero seven`).
    fn digits(&self, rec: &Digits, ctx: &SpanContext) -> String;

    // -- numbers with a unit of some kind ----------------------------------------------------

    /// `Percent{value, marker}` -> `five percent` / `fuenf Promille`.
    fn percent(&self, rec: &Percent, ctx: &SpanContext) -> String;

    /// `Money{value, currency, position, marker, minor_only, case}` -> words. `currency` is a
    /// key of `lexicon.currencies`; its `forms` object is language-defined.
    fn money(&self, rec: &Money, ctx: &SpanContext) -> String;

    /// `Measure{value, unit, glue, case}` -> words. `unit` is a key of `lexicon.units` whose
    /// value is `(one, many)`. `glue == "-"` is the attributive form (`5-km run`).
    fn measure(&self, rec: &Measure, ctx: &SpanContext) -> String;

    // -- dates and times ---------------------------------------------------------------------

    /// `Date{day, month, year, form, case, month_text, day_suffix}` -> words. Numeric two-digit
    /// years follow `patterns.year.two_digit_year`.
    fn date(&self, rec: &Date, ctx: &SpanContext) -> String;

    /// `Time{hour, minute, second, ampm, duration, suffix_consumed, suffix_text}` -> words. A
    /// consumed suffix (`Uhr`, `a.m.`) is re-emitted by the verbalizer, never by the core.
    fn time(&self, rec: &Time, ctx: &SpanContext) -> String;

    /// `Score{left, right}` (`2:1`) -> `two to one`. Default: cardinals joined by
    /// `lexicon.connectives["score"]`.
    fn score(&self, rec: &Score, ctx: &SpanContext) -> String {
        let joiner = self.connective("score");
        let left = self.cardinal(&Cardinal::new(Num::new(&rec.left)), ctx);
        let right = self.cardinal(&Cardinal::new(Num::new(&rec.right)), ctx);
        format!("{left} {joiner} {right}")
    }

    // -- codes -------------------------------------------------------------------------------

    /// `Telephone{groups, country_code, separators}`. Default: every group digit by digit,
    /// groups separated by `", "`; a country code becomes `connectives["plus"]` +
    /// [`Verbalizer::country_code`].
    fn telephone(&self, rec: &Telephone, ctx: &SpanContext) -> String {
        let mut groups: Vec<String> = rec.groups.iter().map(|g| self.digits(&Digits { digits: g.clone() }, ctx)).collect();
        if !rec.country_code.is_empty() {
            let head = format!("{} {}", self.connective("plus"), self.country_code(&rec.country_code, ctx));
            groups.insert(0, head.trim().to_string());
        }
        groups.join(", ")
    }

    /// Reading of the digits after `+` in a telephone number. Default follows
    /// `lexicon.telephone_country_code`: cardinal (`plus neunundvierzig`) or digits
    /// (`plus four nine`, the default).
    fn country_code(&self, digits: &str, ctx: &SpanContext) -> String {
        if self.lexicon().telephone_country_code == CountryCodeReading::Cardinal {
            return self.cardinal(&Cardinal::new(Num::new(digits)), ctx);
        }
        self.digits(&Digits { digits: digits.to_string() }, ctx)
    }

    /// `Version{components, prefix}`. Default: components (see [`Verbalizer::digit_block`])
    /// joined by `connectives["dotted"]` (`8.4.9` -> `eight point four point nine`), the
    /// prefix letters copied in front (`v2` -> `v two`).
    fn version(&self, rec: &Version, ctx: &SpanContext) -> String {
        let sep = format!(" {} ", self.connective("dotted"));
        let body = rec.components.iter().map(|c| self.digit_block(c, ctx)).collect::<Vec<_>>().join(&sep);
        if rec.prefix.is_empty() {
            body
        } else {
            format!("{} {body}", rec.prefix)
        }
    }

    /// A digit block of a version or identifier: a block with a leading zero is read digit by
    /// digit (`04` -> `zero four`), any other as a cardinal.
    fn digit_block(&self, block: &str, ctx: &SpanContext) -> String {
        if block.len() > 1 && block.starts_with('0') {
            return self.digits(&Digits { digits: block.to_string() }, ctx);
        }
        self.cardinal(&Cardinal::new(Num::new(block)), ctx)
    }

    /// `Identifier{parts}` -> letters as written, each digit block read per the language rule
    /// (cardinal / pairs / digit by digit), glue rendered as the language prescribes.
    fn identifier(&self, rec: &Identifier, ctx: &SpanContext) -> String;

    /// `Suffixed{value, suffix: Suffix{kind, glue, chain, ...}, apostrophe}` -> words for the
    /// decade / plural / percent-form / compound / attached-word kinds.
    fn with_suffix(&self, rec: &Suffixed, ctx: &SpanContext) -> String;

    // -- symbols and the rest ----------------------------------------------------------------

    /// `FractionGlyph{glyph, whole, unit, unit_glue}`: [`Verbalizer::fraction_words`] followed
    /// by the unit when one was attached. The value of a glyph fraction is never exactly 1, so
    /// the unit takes its plural (`many`) form from `lexicon.units[unit]` in every language.
    fn fraction_glyph(&self, rec: &FractionGlyph, ctx: &SpanContext) -> String {
        let mut text = self.fraction_words(rec, ctx);
        if !rec.unit.is_empty() {
            let many = match self.lexicon().units.get(&rec.unit) {
                Some((_, many)) => many.as_str(),
                None => rec.unit.as_str(),
            };
            text = format!("{text} {many}").trim().to_string();
        }
        text
    }

    /// The fraction itself, unit excluded. Default: `lexicon.symbols[glyph]`; with a whole
    /// part, the cardinal of `whole` + `connectives["and"]` +
    /// `lexicon.fraction_glyph_with_whole[glyph]` (falling back to the plain glyph word). A
    /// language that glues the parts (`zweieinhalb`) overrides this method only.
    fn fraction_words(&self, rec: &FractionGlyph, ctx: &SpanContext) -> String {
        let lexicon = self.lexicon();
        let glyph = rec.glyph.to_string();
        let word = lexicon.symbol(&glyph).unwrap_or("");
        let whole = match &rec.whole {
            None => return word.to_string(),
            Some(w) => w,
        };
        let word = lexicon.fraction_glyph_with_whole.get(&glyph).map(String::as_str).unwrap_or(word);
        let whole = self.cardinal(&Cardinal::new(whole.clone()), ctx);
        let joiner = self.connective("and");
        format!("{whole} {joiner} {word}").trim().to_string()
    }

    /// `Symbol{glyph, context}`. Default lookup in `lexicon.symbols`: first
    /// `"<glyph>_<context>"`, then `"<glyph>"`; `""` (silent) when neither exists.
    fn symbol(&self, rec: &Symbol, _ctx: &SpanContext) -> String {
        let lexicon = self.lexicon();
        let context = rec.context.as_str();
        if !context.is_empty() {
            if let Some(word) = lexicon.symbol(&format!("{}_{}", rec.glyph, context)) {
                return word.to_string();
            }
        }
        lexicon.symbol(&rec.glyph).unwrap_or("").to_string()
    }

    /// `Electronic{parts, text}`. Default: words as written, digit runs digit by digit,
    /// punctuation through `lexicon.electronic` (unknown punctuation is dropped).
    fn electronic(&self, rec: &Electronic, ctx: &SpanContext) -> String {
        let table = &self.lexicon().electronic;
        let mut words: Vec<String> = Vec::new();
        for part in &rec.parts {
            match part.kind {
                ElectronicPartKind::Word => words.push(part.text.clone()),
                ElectronicPartKind::Digits => words.push(self.digits(&Digits { digits: part.text.clone() }, ctx)),
                ElectronicPartKind::Punct => {
                    if let Some(word) = table.get(&part.text) {
                        if !word.is_empty() {
                            words.push(word.clone());
                        }
                    }
                }
            }
        }
        words.into_iter().filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
    }

    /// `NumberChain{numbers}` (`4-2-3-1`). Default: cardinals separated by a space.
    fn number_chain(&self, rec: &NumberChain, ctx: &SpanContext) -> String {
        rec.numbers.iter().map(|n| self.cardinal(&Cardinal::new(Num::new(n)), ctx)).collect::<Vec<_>>().join(" ")
    }

    /// Join the already rendered ends of a `Range`. `rec.joiner` is dash or word
    /// (`rec.joiner_text` as written); `rec.opener` is the pair word before the left end
    /// (`between`) when present. Returns e.g. `"five to ten percent"`.
    fn range_join(&self, left: &str, right: &str, rec: &Range, ctx: &SpanContext) -> String;

    // -- helpers -----------------------------------------------------------------------------

    /// `lexicon.connectives.get(key, "")` (`_connective` in the reference).
    fn connective(&self, key: &str) -> &str {
        self.lexicon().connective(key)
    }

    /// Minus -> `connectives["minus"] + " "`, plus -> `connectives["plus"] + " "`, none ->
    /// `""`. Shared by every number rendering.
    fn sign_prefix(&self, sign: Sign) -> String {
        match sign {
            Sign::Minus => format!("{} ", self.connective("minus")),
            Sign::Plus => format!("{} ", self.connective("plus")),
            Sign::None => String::new(),
        }
    }
}

/// Context decisions the scanner delegates to the language. Fixed set; no other hook exists.
///
/// `left`/`right` follow the [`SpanContext`] conventions: `left` is up to two words before the
/// number (nearest first, attached trailing `.` kept), `right` is the first few words after
/// the span with leading spaces removed (`""` at the end of the input or line).
pub trait LangHooks: Send + Sync {
    /// Called for `<digits>.` when the dot was not consumed by an earlier class and the text
    /// after the dot does not start with a digit.
    fn dot_after_number(&self, left: &[String], right: &str, ctx: &DotContext) -> DotDecision;

    /// True when `right` begins a new sentence. Used by the core for the consumed-dot rule: a
    /// dot swallowed by a span (`a.m.`, `15.12.`, `5 Std.`) is restored iff the span ends the
    /// input or `sentence_start(right)` is true.
    fn sentence_start(&self, right: &str) -> bool;

    /// Positive year signals only (`in`, `since`, month names, `AD`...). Called for a bare
    /// number inside `patterns.year.context_window` but outside `bare_window`, after the core
    /// has already ruled out the negative signals (`non_year_left/right`).
    fn year_context(&self, left: &[String], right: &str) -> bool;

    /// Classify a chain of letters glued to a number: `number` is the number as written
    /// (`"1990"`, `"'90"`, `"5"`), `glue` is `""`, `"-"` or the percent marker, `chain` is the
    /// whole hyphen-joined tail (`"s"`, `"year-old"`, `"kg-Sack"`, `"ige"`, `"K"`). Return
    /// [`Suffix::none`] when the chain is an unrelated word.
    fn attached_suffix(&self, number: &str, glue: &str, chain: &str) -> Suffix;

    /// Grammatical case implied by the words before a number for a record of class `cls` (a
    /// measure may follow other rules than an ordinal, e.g. the dative of `vor 1 Jahr`).
    /// Default: [`Case::None`].
    fn case_hint(&self, _left: &[String], _cls: Cls) -> Case {
        Case::None
    }

    /// Word for an exact `1` read as a cardinal, given the text after it (`"one"`;
    /// `"ein"`/`"eins"` depending on what follows).
    fn one_form(&self, right: &str) -> String;

    /// `token` is a word with its attached dot (`"Dr."`, `"No."`, `"B."`). Return
    /// [`Guard::KeepDot`] when the dot is an abbreviation dot (not a sentence end), otherwise
    /// [`Guard::SentenceEnd`]. Two-word abbreviations (`z. B.`) see their first word in
    /// `left[0]`.
    fn abbrev_guard(&self, token: &str, left: &[String], right: &str) -> Guard;
}

/// Everything the core needs for one language.
pub struct LanguageModule {
    pub code: &'static str,
    pub patterns: Arc<Patterns>,
    pub lexicon: Arc<Lexicon>,
    pub hooks: Box<dyn LangHooks>,
    pub verbalizer: Box<dyn Verbalizer>,
}

impl std::fmt::Debug for LanguageModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanguageModule").field("code", &self.code).finish_non_exhaustive()
    }
}

/// Registered language codes, sorted (`available_languages()` in the reference).
const REGISTRY: &[&str] = &["de", "en"];

pub fn available_languages() -> &'static [&'static str] {
    REGISTRY
}

/// Reduce `code` to the registered primary subtag (`"en-US"` -> `"en"`, `"de_AT"` -> `"de"`),
/// or report an unknown language.
pub fn resolve_language_code(code: &str) -> Result<&'static str, TextNormError> {
    let folded = fold(code);
    let key = folded.split('-').next().unwrap_or("").split('_').next().unwrap_or("");
    REGISTRY
        .iter()
        .copied()
        .find(|c| *c == key)
        .ok_or_else(|| TextNormError::UnknownLanguage { code: code.to_string(), available: REGISTRY })
}

/// Build the language module for `code` (`get_language` in the reference). Fails with
/// [`TextNormError::UnknownLanguage`] for an unregistered code and with
/// [`TextNormError::NotImplemented`] while the language module is still a stub.
pub fn get_language(code: &str) -> Result<LanguageModule, TextNormError> {
    match resolve_language_code(code)? {
        "en" => en::build(),
        "de" => de::build(),
        other => Err(TextNormError::NotImplemented(other)),
    }
}

/// Convenience for a language `build()`: load the tables and bundle them with the hooks and
/// verbalizer constructors (both receive shared handles to the same tables).
pub fn build_module<H, V>(
    code: &'static str,
    make_hooks: impl FnOnce(Arc<Patterns>, Arc<Lexicon>) -> Result<H, TextNormError>,
    make_verbalizer: impl FnOnce(Arc<Patterns>, Arc<Lexicon>) -> Result<V, TextNormError>,
) -> Result<LanguageModule, TextNormError>
where
    H: LangHooks + 'static,
    V: Verbalizer + 'static,
{
    let (patterns, lexicon) = super::data::load_tables(code)?;
    let patterns = Arc::new(patterns);
    let lexicon = Arc::new(lexicon);
    let hooks = make_hooks(Arc::clone(&patterns), Arc::clone(&lexicon))?;
    let verbalizer = make_verbalizer(Arc::clone(&patterns), Arc::clone(&lexicon))?;
    Ok(LanguageModule { code, patterns, lexicon, hooks: Box::new(hooks), verbalizer: Box::new(verbalizer) })
}

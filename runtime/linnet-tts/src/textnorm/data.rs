//! Typed readers for `data/<lang>/patterns.json` and `data/<lang>/lexicon.json`.
//!
//! The JSON files live in the Python package and are embedded here with `include_str!`, so there
//! is exactly one copy of every table in the repository. The structs mirror
//! `python/linnet_tts_torch/textnorm/data/schema.md`:
//!
//! * `patterns.json` has a **closed** key set, so [`Patterns`] and its sections reject unknown
//!   keys (`deny_unknown_fields`); a new key needs a reader in both implementations and a
//!   `schema_version` bump.
//! * `lexicon.json` has the core keys (typed below) plus any number of **language-free** keys
//!   read only by the language module (`ones`, `tens`, `case_en`, ...). Those are kept in
//!   [`Lexicon::extra`] and deserialized by the language module with [`Lexicon::extra_as`].
//!
//! Defaults follow the `.get(key, default)` fallbacks of `scanner.py`; keys the reference indexes
//! directly (`number`, `year`, `date`, `time`) are required here too.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::classes::AmPm;
use super::TextNormError;

/// Embedded data files of every registered language: `(code, patterns.json, lexicon.json)`.
const EMBEDDED: &[(&str, &str, &str)] = &[
    (
        "de",
        include_str!("../../../../python/linnet_tts_torch/textnorm/data/de/patterns.json"),
        include_str!("../../../../python/linnet_tts_torch/textnorm/data/de/lexicon.json"),
    ),
    (
        "en",
        include_str!("../../../../python/linnet_tts_torch/textnorm/data/en/patterns.json"),
        include_str!("../../../../python/linnet_tts_torch/textnorm/data/en/lexicon.json"),
    ),
];

/// Schema version both implementations read.
pub const SCHEMA_VERSION: u32 = 1;

/// Read the embedded `patterns.json` and `lexicon.json` of `code` (`load_tables` in the
/// reference). Fails on an unknown code, on malformed JSON, on a `patterns.json` key the schema
/// does not list and on a `language`/`schema_version` mismatch.
pub fn load_tables(code: &str) -> Result<(Patterns, Lexicon), TextNormError> {
    let (_, patterns_json, lexicon_json) = EMBEDDED
        .iter()
        .find(|(c, _, _)| *c == code)
        .ok_or_else(|| TextNormError::Data(format!("no embedded tables for language {code:?}")))?;
    let patterns: Patterns = serde_json::from_str(patterns_json)
        .map_err(|e| TextNormError::Data(format!("data/{code}/patterns.json: {e}")))?;
    let lexicon: Lexicon = serde_json::from_str(lexicon_json)
        .map_err(|e| TextNormError::Data(format!("data/{code}/lexicon.json: {e}")))?;
    for (file, version, language) in [
        ("patterns.json", patterns.schema_version, patterns.language.as_str()),
        ("lexicon.json", lexicon.schema_version, lexicon.language.as_str()),
    ] {
        if version != SCHEMA_VERSION {
            return Err(TextNormError::Data(format!(
                "data/{code}/{file}: schema_version {version} (expected {SCHEMA_VERSION})"
            )));
        }
        if language != code {
            return Err(TextNormError::Data(format!("data/{code}/{file}: language {language:?} (expected {code:?})")));
        }
    }
    Ok((patterns, lexicon))
}

// ---------------------------------------------------------------- patterns.json

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patterns {
    pub schema_version: u32,
    pub language: String,
    pub number: NumberCfg,
    pub year: YearCfg,
    pub date: DateCfg,
    pub time: TimeCfg,
    #[serde(default)]
    pub money: MoneyCfg,
    #[serde(default)]
    pub ordinal: OrdinalCfg,
    #[serde(default = "one")]
    pub enumerator_min_lines: usize,
    #[serde(default)]
    pub telephone: TelephoneCfg,
    #[serde(default)]
    pub identifier: IdentifierCfg,
    #[serde(default)]
    pub version: VersionCfg,
    #[serde(default)]
    pub range: RangeCfg,
    #[serde(default)]
    pub electronic: ElectronicCfg,
}

fn one() -> usize {
    1
}
fn six() -> usize {
    6
}
fn fifteen() -> usize {
    15
}
fn three() -> usize {
    3
}
fn seven() -> usize {
    7
}
fn yes() -> bool {
    true
}
fn colon() -> Vec<String> {
    vec![":".to_string()]
}
fn dmy() -> DateOrder {
    DateOrder::Dmy
}
fn marker_none() -> DayMarker {
    DayMarker::None
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumberCfg {
    /// The decimal separator character (`"."` EN, `","` DE).
    pub decimal_sep: String,
    /// Digit-group separators accepted between groups of exactly three digits.
    pub group_seps: Vec<String>,
    /// A single ASCII space may separate groups of three (`1 000`).
    #[serde(default)]
    pub allow_space_group_sep: bool,
    /// `.5` is a decimal.
    #[serde(default)]
    pub allow_leading_decimal_sep: bool,
    /// An ungrouped digit run longer than this is DIGITS, not CARDINAL.
    #[serde(default = "six")]
    pub max_bare_cardinal_digits: usize,
    /// A grouped number with more digits than this is DIGITS.
    #[serde(default = "fifteen")]
    pub max_grouped_cardinal_digits: usize,
    /// Minimal number of components for `a.b.c` to be a VERSION without a prefix word.
    #[serde(default = "three")]
    pub dotted_min_components: usize,
}

/// `year.two_digit_year`: how a two-digit year in a date is read (used by the verbalizers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum TwoDigitYear {
    #[serde(rename = "expand")]
    Expand,
    #[serde(rename = "cardinal")]
    Cardinal,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct YearCfg {
    /// Inclusive range of four-digit numbers read as YEAR without context.
    pub bare_window: (u32, u32),
    /// Range read as YEAR only when `LangHooks::year_context` is true.
    pub context_window: (u32, u32),
    pub two_digit_year: TwoDigitYear,
    /// With `Expand`: `00..=pivot` -> 20xx, `pivot+1..=99` -> 19xx.
    pub two_digit_pivot: u32,
    /// An operator glyph adjacent to the number cancels YEAR; a letter entry (`x`) is also the
    /// dimension operator between digits.
    #[serde(default)]
    pub non_year_operators: Vec<String>,
}

/// `date.order`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum DateOrder {
    #[serde(rename = "MDY")]
    Mdy,
    #[serde(rename = "DMY")]
    Dmy,
}

/// `date.day_marker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum DayMarker {
    #[serde(rename = "ordinal_suffix")]
    OrdinalSuffix,
    #[serde(rename = "dot")]
    Dot,
    #[serde(rename = "none")]
    None,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DateCfg {
    #[serde(default = "dmy")]
    pub order: DateOrder,
    #[serde(default)]
    pub auto_swap: bool,
    #[serde(default)]
    pub numeric_separators: Vec<String>,
    #[serde(default = "yes")]
    pub iso: bool,
    #[serde(default)]
    pub day_month_trailing_dot: bool,
    /// `month_day`, `day_month`, `day_of_month`.
    #[serde(default)]
    pub text_forms: Vec<String>,
    #[serde(default = "marker_none")]
    pub day_marker: DayMarker,
    #[serde(default)]
    pub day_marker_required: bool,
    #[serde(default)]
    pub of_words: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeCfg {
    #[serde(default = "colon")]
    pub separators: Vec<String>,
    #[serde(default)]
    pub dot_separator_with_suffix: bool,
    #[serde(default)]
    pub suffix_words: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoneyCfg {
    #[serde(default)]
    pub price_dash: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrdinalCfg {
    /// Letter suffixes that make an ordinal; matched case-insensitively.
    #[serde(default)]
    pub suffixes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TelephoneCfg {
    /// Shape grammar: `d` = any digit, a literal digit = itself, `?` = previous element
    /// optional, any other character = a literal separator.
    #[serde(default)]
    pub shapes: Vec<String>,
    #[serde(default = "three")]
    pub trigger_min_digits: usize,
    #[serde(default = "seven")]
    pub min_digits: usize,
}

impl Default for TelephoneCfg {
    fn default() -> Self {
        TelephoneCfg { shapes: Vec::new(), trigger_min_digits: 3, min_digits: 7 }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentifierCfg {
    /// `ALLCAPS 123` with a space is one identifier.
    #[serde(default)]
    pub allcaps_space_glue: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionCfg {
    /// Glued letters that make `v2`, `V1.0` a VERSION.
    #[serde(default)]
    pub prefixes: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RangeCfg {
    /// Words that join two numbers into a RANGE; matched exactly.
    #[serde(default)]
    pub joiner_words: Vec<String>,
    /// Opener/joiner pairs (`["between", "and"]`); matched exactly.
    #[serde(default)]
    pub pair_words: Vec<(String, String)>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElectronicCfg {
    /// URL prefixes removed silently before reading an address (tried in file order).
    #[serde(default)]
    pub schemes_dropped: Vec<String>,
    /// Letter blocks that mark an address when followed by `.` and a letter/digit; matched
    /// case-insensitively.
    #[serde(default)]
    pub host_prefixes: Vec<String>,
}

// ---------------------------------------------------------------- lexicon.json

/// One entry of `lexicon["currencies"]`. `forms` is opaque to the core: its keys are chosen by
/// the language module.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurrencyEntry {
    /// Surfaces that may stand before the amount, glued or spaced (`$5`, `US$ 5`).
    #[serde(default)]
    pub symbols: Vec<String>,
    /// Surfaces recognized after the amount.
    #[serde(default)]
    pub words: Vec<String>,
    /// Minor-unit surfaces recognized after the amount (`cents`).
    #[serde(default)]
    pub minor_words: Vec<String>,
    /// Words/minor words allowed after a decimal amount; `None` = no restriction.
    #[serde(default)]
    pub decimal_words: Option<Vec<String>>,
    /// Spoken forms, language-defined.
    #[serde(default)]
    pub forms: serde_json::Value,
}

/// One entry of `lexicon["scales"]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaleEntry {
    pub exp: i32,
    /// May follow the number after a space (`5 Mio.`).
    #[serde(default)]
    pub standalone: bool,
}

/// `lexicon["telephone_country_code"]`: reading of the digits after `+`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum CountryCodeReading {
    #[default]
    #[serde(rename = "digits")]
    Digits,
    #[serde(rename = "cardinal")]
    Cardinal,
}

/// Core keys of `lexicon.json` (typed) plus the language-free keys (`extra`). Maps are
/// `BTreeMap`s: the reference relies on no dictionary ordering (surfaces are unique across the
/// currency entries, which `tests` below pins), so the order of a JSON object is irrelevant.
#[derive(Debug, Clone, Deserialize)]
pub struct Lexicon {
    pub schema_version: u32,
    pub language: String,
    /// Full month names, index 0 = January.
    #[serde(default)]
    pub months: Vec<String>,
    /// Abbreviation surface -> month number 1..=12; a surface may end with a dot.
    #[serde(default)]
    pub month_abbr: BTreeMap<String, u32>,
    #[serde(default)]
    pub weekdays: Vec<String>,
    #[serde(default)]
    pub weekday_abbr: Vec<String>,
    /// Meridiem surface -> normalized value; empty when the language has none.
    #[serde(default)]
    pub ampm: BTreeMap<String, AmPm>,
    /// ISO code -> entry.
    #[serde(default)]
    pub currencies: BTreeMap<String, CurrencyEntry>,
    /// Scale surface (`k`, `Mio.`) -> entry.
    #[serde(default)]
    pub scales: BTreeMap<String, ScaleEntry>,
    /// Unit surface -> `(one, many)`.
    #[serde(default)]
    pub units: BTreeMap<String, (String, String)>,
    #[serde(default)]
    pub units_attached_only: Vec<String>,
    #[serde(default)]
    pub units_spaced_only: Vec<String>,
    /// Glyph (optionally with `_<context>`) -> spoken form.
    #[serde(default)]
    pub symbols: BTreeMap<String, String>,
    #[serde(default)]
    pub fraction_glyph_with_whole: BTreeMap<String, String>,
    #[serde(default)]
    pub connectives: BTreeMap<String, String>,
    #[serde(default)]
    pub electronic: BTreeMap<String, String>,
    #[serde(default)]
    pub year_left: Vec<String>,
    #[serde(default)]
    pub year_right: Vec<String>,
    #[serde(default)]
    pub non_year_left: Vec<String>,
    #[serde(default)]
    pub non_year_right: Vec<String>,
    #[serde(default)]
    pub digits_triggers_left: Vec<String>,
    #[serde(default)]
    pub telephone_triggers: Vec<String>,
    #[serde(default)]
    pub identifier_stoplist: Vec<String>,
    #[serde(default)]
    pub abbrev_guard: Vec<String>,
    #[serde(default)]
    pub abbrev_guard_before_digit: Vec<String>,
    #[serde(default)]
    pub sentence_starters: Vec<String>,
    #[serde(default)]
    pub coordinators: Vec<String>,
    #[serde(default)]
    pub telephone_country_code: CountryCodeReading,
    /// Language-free keys (`ones`, `tens`, `case_en`, ...), untouched by the core.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Lexicon {
    /// Deserialize the language-free keys into the language module's own struct
    /// (`#[derive(Deserialize)]` over the keys it reads; add `#[serde(default)]` where the
    /// reference uses `.get()`).
    pub fn extra_as<T: serde::de::DeserializeOwned>(&self) -> Result<T, TextNormError> {
        serde_json::from_value(serde_json::Value::Object(self.extra.clone()))
            .map_err(|e| TextNormError::Data(format!("lexicon.json ({}): {e}", self.language)))
    }

    /// `lexicon["connectives"].get(key, "")`.
    pub fn connective(&self, key: &str) -> &str {
        self.connectives.get(key).map(String::as_str).unwrap_or("")
    }

    /// `lexicon["symbols"].get(glyph)`.
    pub fn symbol(&self, key: &str) -> Option<&str> {
        self.symbols.get(key).map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_embedded_language_parses() {
        for (code, _, _) in EMBEDDED {
            let (patterns, lexicon) = load_tables(code).unwrap_or_else(|e| panic!("{code}: {e}"));
            assert_eq!(patterns.language, *code);
            assert_eq!(lexicon.months.len(), 12, "{code}: months");
            assert!(lexicon.connectives.contains_key("dotted"), "{code}: connectives.dotted");
            // the reference builds `currency_surfaces` from a dict walk where a later entry
            // would overwrite an earlier one; the port uses an ordered map, so the surfaces
            // must be unique for both to agree
            let mut seen = HashSet::new();
            for (currency, entry) in &lexicon.currencies {
                for s in entry.symbols.iter().chain(&entry.words).chain(&entry.minor_words) {
                    assert!(seen.insert(s.clone()), "{code}: currency surface {s:?} of {currency} is not unique");
                }
            }
            let mut stripped = HashSet::new();
            for abbr in lexicon.month_abbr.keys() {
                stripped.insert(abbr.trim_end_matches('.').to_string());
            }
            for (abbr, month) in &lexicon.month_abbr {
                let key = abbr.trim_end_matches('.');
                for (other, other_month) in &lexicon.month_abbr {
                    if other.trim_end_matches('.') == key {
                        assert_eq!(month, other_month, "{code}: month_abbr {abbr:?}/{other:?} disagree");
                    }
                }
            }
        }
    }

    #[test]
    fn unknown_language_is_a_data_error() {
        assert!(matches!(load_tables("xx"), Err(TextNormError::Data(_))));
    }
}

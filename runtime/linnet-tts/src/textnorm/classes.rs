//! Typed records produced by the scanner and consumed by a language's `Verbalizer` (port of
//! `textnorm/classes.py`).
//!
//! Every record mirrors the reference dataclass field by field. Numbers are kept as digit
//! strings (never converted to integers by the core): leading zeros, trailing decimal zeros and
//! the exact grouping of the input survive to the verbalizer. All numeric strings contain ASCII
//! digits only.
//!
//! Where the reference uses string constants (`SUFFIX_*`, `CASE_*`, `DOT_*`, `GUARD_*`, the
//! `form`/`position`/`kind`/`joiner`/`context` fields) this port uses enums whose `as_str()`
//! returns the reference spelling, so that data lookups built from them (`"<glyph>_<context>"`)
//! are identical.

/// A number as written: integer digits, optional fraction digits, sign and scale.
///
/// * `digits`     integer part without separators (`"1234"`); `""` for a leading-separator
///   decimal such as `.5`.
/// * `frac`       fraction digits after the decimal separator, `None` when absent. `"50"` for
///   `2.50` (trailing zeros are preserved).
/// * `sign`       [`Sign::None`], [`Sign::Minus`] or [`Sign::Plus`] (U+2212 is normalized to minus).
/// * `grouped`    true when the integer part was written with group separators (`1,234`).
/// * `scale_exp`  power of ten of an attached scale word/abbreviation (`$5k` -> 3,
///   `3 Mio.` -> 6), `None` when none.
/// * `scale_text` the scale surface form as written (`"k"`, `"Mio."`, `"million"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Num {
    pub digits: String,
    pub frac: Option<String>,
    pub sign: Sign,
    pub grouped: bool,
    pub scale_exp: Option<i32>,
    pub scale_text: String,
}

impl Num {
    /// `Num(digits=...)` with every other field at its default.
    pub fn new(digits: &str) -> Self {
        Num {
            digits: digits.to_string(),
            frac: None,
            sign: Sign::None,
            grouped: false,
            scale_exp: None,
            scale_text: String::new(),
        }
    }

    /// Exactly the integer 1 (`"1"`, no fraction, no sign, no scale).
    pub fn is_one(&self) -> bool {
        self.digits == "1" && self.frac.is_none() && self.sign == Sign::None && self.scale_exp.is_none()
    }
}

/// Sign of a number (`""`, `"-"`, `"+"` in the reference).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sign {
    #[default]
    None,
    Minus,
    Plus,
}

impl Sign {
    pub fn as_str(self) -> &'static str {
        match self {
            Sign::None => "",
            Sign::Minus => "-",
            Sign::Plus => "+",
        }
    }
}

/// Result of `LangHooks::attached_suffix`: what a letter chain glued to a number means.
///
/// * `kind`      one of the [`SuffixKind`] values.
/// * `glue`      `""` (directly attached), `"-"` (hyphen) or `"%"` (after a percent sign).
/// * `chain`     the whole chain after the glue, hyphens included (`"year-old"`, `"kg-Sack"`,
///   `"ige"`, `"s"`).
/// * `ending`    optional grammatical ending extracted by the hook (`"e"` in `50%ige`).
/// * `unit`      for [`SuffixKind::Unit`]: the lexicon `units` key.
/// * `scale_exp` for [`SuffixKind::Scale`]: the power of ten.
/// * `elements`  for [`SuffixKind::Compound`]: the hyphen-separated elements of the chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suffix {
    pub kind: SuffixKind,
    pub glue: String,
    pub chain: String,
    pub ending: String,
    pub unit: String,
    pub scale_exp: Option<i32>,
    pub elements: Vec<String>,
}

impl Suffix {
    /// `Suffix(kind)` with every other field at its default.
    pub fn of_kind(kind: SuffixKind) -> Self {
        Suffix {
            kind,
            glue: String::new(),
            chain: String::new(),
            ending: String::new(),
            unit: String::new(),
            scale_exp: None,
            elements: Vec::new(),
        }
    }

    /// `Suffix(kind, glue, chain)`.
    pub fn new(kind: SuffixKind, glue: &str, chain: &str) -> Self {
        let mut s = Self::of_kind(kind);
        s.glue = glue.to_string();
        s.chain = chain.to_string();
        s
    }

    /// `Suffix(SUFFIX_NONE)`: the chain is not a suffix.
    pub fn none() -> Self {
        Self::of_kind(SuffixKind::None)
    }
}

/// `SUFFIX_*` constants of the reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SuffixKind {
    /// 1990s, '90s, 1990er, 1990ern
    Decade,
    /// 30s, 100s, 5s
    Plural,
    /// 1st (when a language reports it through the hook)
    Ordinal,
    /// 50%ige, 5-prozentig
    Percent,
    /// 10km, 5-km
    Unit,
    /// 5k, 3Mio.
    Scale,
    /// 4K, 5G, 320i
    Identifier,
    /// 5-kg-Sack, 3-Zimmer-Wohnung
    Compound,
    /// 5-year-old, 2x, 3-fach, 10-Jaehrige
    Word,
    /// the chain is not a suffix; leave it outside the span
    None,
}

impl SuffixKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SuffixKind::Decade => "decade",
            SuffixKind::Plural => "plural",
            SuffixKind::Ordinal => "ordinal",
            SuffixKind::Percent => "percent",
            SuffixKind::Unit => "unit",
            SuffixKind::Scale => "scale",
            SuffixKind::Identifier => "identifier",
            SuffixKind::Compound => "compound",
            SuffixKind::Word => "word",
            SuffixKind::None => "none",
        }
    }
}

/// Grammatical case hints returned by `LangHooks::case_hint` (`CASE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Case {
    #[default]
    None,
    Nom,
    Dat,
    Ein,
}

impl Case {
    pub fn as_str(self) -> &'static str {
        match self {
            Case::None => "none",
            Case::Nom => "nom",
            Case::Dat => "dat",
            Case::Ein => "ein",
        }
    }
}

/// Record classes a `LangHooks::case_hint` question is asked for (`CLS_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cls {
    Ordinal,
    Date,
    Measure,
    Money,
}

impl Cls {
    pub fn as_str(self) -> &'static str {
        match self {
            Cls::Ordinal => "ordinal",
            Cls::Date => "date",
            Cls::Measure => "measure",
            Cls::Money => "money",
        }
    }
}

/// Results of `LangHooks::dot_after_number` (`DOT_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DotDecision {
    /// The dot belongs to the number (ordinal marker).
    Ordinal,
    /// The dot stays outside the span.
    SentenceEnd,
    /// The number starts a list item; the dot stays, the number is a cardinal.
    Enumerator,
}

/// Results of `LangHooks::abbrev_guard` (`GUARD_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guard {
    KeepDot,
    SentenceEnd,
}

/// Normalized meridiem values of [`Time::ampm`] (the values of `lexicon["ampm"]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Deserialize)]
pub enum AmPm {
    #[serde(rename = "am")]
    Am,
    #[serde(rename = "pm")]
    Pm,
}

impl AmPm {
    pub fn as_str(self) -> &'static str {
        match self {
            AmPm::Am => "am",
            AmPm::Pm => "pm",
        }
    }
}

// ---------------------------------------------------------------- span records

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cardinal {
    pub value: Num,
    /// `LangHooks::one_form` result when `value.is_one()`, else `""`.
    pub one_form: String,
    /// True when a year reading was ruled out by an explicit signal.
    pub forced: bool,
}

impl Cardinal {
    pub fn new(value: Num) -> Self {
        Cardinal { value, one_form: String::new(), forced: false }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ordinal {
    pub value: Num,
    pub case: Case,
    /// True when the ordinal is the day of a date (set by the RANGE pass).
    pub date_day: bool,
    /// Written suffix (`"st"`), `"."` for a dot marker.
    pub suffix: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decimal {
    pub value: Num,
}

/// `glyph` is one of [`FRACTION_GLYPHS`]; `whole` is the `2` of `2½` (`None` for a lone glyph).
/// `unit` is a `lexicon["units"]` key when a unit follows the glyph (`2½ km`; `½ cup` is not:
/// `cup` is a plain word), `""` otherwise; `unit_glue` is `""` for an attached unit and `" "`
/// for a spaced one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FractionGlyph {
    pub glyph: char,
    pub whole: Option<Num>,
    pub unit: String,
    pub unit_glue: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Percent {
    pub value: Num,
    /// `"%"` or the per-mille sign.
    pub marker: String,
}

/// Position of the currency marker relative to the amount.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Position {
    /// Symbol before the number (`$5`).
    Prefix,
    /// Marker after the number (`5 EUR`).
    Suffix,
}

impl Position {
    pub fn as_str(self) -> &'static str {
        match self {
            Position::Prefix => "prefix",
            Position::Suffix => "suffix",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Money {
    pub value: Num,
    /// Key of `lexicon["currencies"]`.
    pub currency: String,
    pub position: Position,
    /// The currency surface as written (`"$"`, `"EUR"`, `"euros"`).
    pub marker: String,
    /// The amount is in the minor unit (`50 cents`).
    pub minor_only: bool,
    pub case: Case,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measure {
    pub value: Num,
    /// Key of `lexicon["units"]`.
    pub unit: String,
    /// `""` attached, `" "` spaced, `"-"` attributive hyphen.
    pub glue: String,
    pub case: Case,
}

/// Written form of a [`Date`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DateForm {
    /// May 12
    MonthDay,
    /// 24 June, 3. Maerz
    DayMonth,
    /// 4th of July
    DayOfMonth,
    /// 05/12/2015, 3.3.2026, 2015-05-12, 15.12.
    Numeric,
}

impl DateForm {
    pub fn as_str(self) -> &'static str {
        match self {
            DateForm::MonthDay => "month_day",
            DateForm::DayMonth => "day_month",
            DateForm::DayOfMonth => "day_of_month",
            DateForm::Numeric => "numeric",
        }
    }
}

/// `day`/`year` are digit strings as written (`"03"`, `"26"`); `month` is 1..=12. `year` is
/// `None` when absent. `month_text` is the month as written for text forms (`"Sept."`), `""`
/// for numeric forms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Date {
    pub day: String,
    pub month: u32,
    pub year: Option<String>,
    pub form: DateForm,
    pub case: Case,
    pub month_text: String,
    /// `"rd"` in `3rd March`, `"."` for a dot marker, else `""`.
    pub day_suffix: String,
}

/// `hour`/`minute`/`second` are digit strings as written (`"08"`, `"05"`).
///
/// `ampm` is the normalized meridiem or `None` (`""` in the reference). `duration` is true for
/// `h:mm:ss`. `suffix_consumed` is true when the span swallowed a suffix word (`Uhr`) or an
/// am/pm form; `suffix_text` is that suffix as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Time {
    pub hour: String,
    pub minute: Option<String>,
    pub second: Option<String>,
    pub ampm: Option<AmPm>,
    pub duration: bool,
    pub suffix_consumed: bool,
    pub suffix_text: String,
}

impl Time {
    /// `Time(hour=...)` with every other field at its default.
    pub fn new(hour: &str) -> Self {
        Time {
            hour: hour.to_string(),
            minute: None,
            second: None,
            ampm: None,
            duration: false,
            suffix_consumed: false,
            suffix_text: String::new(),
        }
    }
}

/// `N:M` that is not a valid clock time (2:1, 100:1, 25:30).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Score {
    pub left: String,
    pub right: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Year {
    pub value: Num,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Telephone {
    /// Digit groups as written, country code excluded.
    pub groups: Vec<String>,
    /// Digits after a leading `+`, `""` when none.
    pub country_code: String,
    /// Separator between group i and i+1 (`" "`, `"-"`, ...).
    pub separators: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Digits {
    pub digits: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Version {
    /// Digit strings (`["8", "4", "9"]`, `["8", "04"]`).
    pub components: Vec<String>,
    /// `"v"` in `v8.8.1`.
    pub prefix: String,
}

/// Kind of an [`IdentifierPart`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentifierPartKind {
    Letters,
    Digits,
    /// `" "` or `"-"`.
    Glue,
}

impl IdentifierPartKind {
    pub fn as_str(self) -> &'static str {
        match self {
            IdentifierPartKind::Letters => "letters",
            IdentifierPartKind::Digits => "digits",
            IdentifierPartKind::Glue => "glue",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentifierPart {
    pub kind: IdentifierPartKind,
    pub text: String,
}

impl IdentifierPart {
    pub fn new(kind: IdentifierPartKind, text: &str) -> Self {
        IdentifierPart { kind, text: text.to_string() }
    }
}

/// Letters and digits glued together (RTX3080, B2B, COVID-19, RTX 4090, 5G-Netz).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identifier {
    pub parts: Vec<IdentifierPart>,
}

/// A number with a suffix the language hook classified (decade, plural, percent form, hyphen
/// compound, attached word).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suffixed {
    pub value: Num,
    pub suffix: Suffix,
    /// `'90s`: a leading apostrophe was part of the span.
    pub apostrophe: bool,
}

/// Three or more numbers joined by hyphens (`4-2-3-1`): read as cardinals in a row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumberChain {
    pub numbers: Vec<String>,
}

/// Context of a [`Symbol`] (`""`, `"between_numbers"`, ... in the reference).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SymbolContext {
    #[default]
    None,
    BetweenNumbers,
    AfterNumber,
    AfterLetter,
    BeforeNumber,
    /// A spaced hyphen inside an arithmetic row.
    Operator,
}

impl SymbolContext {
    pub fn as_str(self) -> &'static str {
        match self {
            SymbolContext::None => "",
            SymbolContext::BetweenNumbers => "between_numbers",
            SymbolContext::AfterNumber => "after_number",
            SymbolContext::AfterLetter => "after_letter",
            SymbolContext::BeforeNumber => "before_number",
            SymbolContext::Operator => "operator",
        }
    }
}

/// `glyph` as written (`"&"`, the multiplication sign, `"#"`, `"§§"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    pub glyph: String,
    pub context: SymbolContext,
}

/// Kind of an [`ElectronicPart`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectronicPartKind {
    Word,
    Digits,
    Punct,
}

impl ElectronicPartKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ElectronicPartKind::Word => "word",
            ElectronicPartKind::Digits => "digits",
            ElectronicPartKind::Punct => "punct",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElectronicPart {
    pub kind: ElectronicPartKind,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Electronic {
    pub parts: Vec<ElectronicPart>,
    /// The span as written (scheme already removed).
    pub text: String,
}

/// How the two ends of a [`Range`] were joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Joiner {
    Dash,
    Word,
}

impl Joiner {
    pub fn as_str(self) -> &'static str {
        match self {
            Joiner::Dash => "dash",
            Joiner::Word => "word",
        }
    }
}

/// Two adjacent numeric spans joined by a dash or a joiner word.
///
/// `joiner_text` is the joiner as written (`"-"`, `"to"`, `"bis"`). `opener` is the pair word
/// found before the left end (`"between"`, `"zwischen"`) or `""`. The ends are already
/// de-duplicated by the RANGE pass (a unit, currency or percent shared by both ends is kept on
/// the right end only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Range {
    pub left: Box<Record>,
    pub right: Box<Record>,
    pub joiner: Joiner,
    pub joiner_text: String,
    pub opener: String,
}

/// Every record the scanner or the RANGE pass can produce (the reference passes these as
/// untyped `object`s and dispatches with `isinstance`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Record {
    Cardinal(Cardinal),
    Ordinal(Ordinal),
    Decimal(Decimal),
    FractionGlyph(FractionGlyph),
    Percent(Percent),
    Money(Money),
    Measure(Measure),
    Date(Date),
    Time(Time),
    Score(Score),
    Year(Year),
    Telephone(Telephone),
    Digits(Digits),
    Version(Version),
    Identifier(Identifier),
    Suffixed(Suffixed),
    NumberChain(NumberChain),
    Symbol(Symbol),
    Electronic(Electronic),
    Range(Range),
}

impl Record {
    /// Reference class name (`type(record).__name__`), for diagnostics and the differential
    /// span dump.
    pub fn class_name(&self) -> &'static str {
        match self {
            Record::Cardinal(_) => "Cardinal",
            Record::Ordinal(_) => "Ordinal",
            Record::Decimal(_) => "Decimal",
            Record::FractionGlyph(_) => "FractionGlyph",
            Record::Percent(_) => "Percent",
            Record::Money(_) => "Money",
            Record::Measure(_) => "Measure",
            Record::Date(_) => "Date",
            Record::Time(_) => "Time",
            Record::Score(_) => "Score",
            Record::Year(_) => "Year",
            Record::Telephone(_) => "Telephone",
            Record::Digits(_) => "Digits",
            Record::Version(_) => "Version",
            Record::Identifier(_) => "Identifier",
            Record::Suffixed(_) => "Suffixed",
            Record::NumberChain(_) => "NumberChain",
            Record::Symbol(_) => "Symbol",
            Record::Electronic(_) => "Electronic",
            Record::Range(_) => "Range",
        }
    }

    /// The `case` field of a cased record (`Ordinal`, `Money`, `Measure`, `Date`), else
    /// [`Case::None`] (`_case_of` in `ranges.py`).
    pub fn case(&self) -> Case {
        match self {
            Record::Ordinal(r) => r.case,
            Record::Money(r) => r.case,
            Record::Measure(r) => r.case,
            Record::Date(r) => r.case,
            _ => Case::None,
        }
    }

    /// True for the record classes that carry a grammatical `case` field (`CASED_RECORDS`).
    pub fn is_cased(&self) -> bool {
        matches!(self, Record::Ordinal(_) | Record::Money(_) | Record::Measure(_) | Record::Date(_))
    }

    /// Overwrite the `case` field of a cased record; no-op for the others.
    pub fn set_case(&mut self, case: Case) {
        match self {
            Record::Ordinal(r) => r.case = case,
            Record::Money(r) => r.case = case,
            Record::Measure(r) => r.case = case,
            Record::Date(r) => r.case = case,
            _ => {}
        }
    }
}

// ---------------------------------------------------------------- constants

/// Glyphs the scanner classifies as FRACTION-glyph (the sanitizer leaves them untouched).
pub const FRACTION_GLYPHS: &[char] = &[
    '\u{BC}', '\u{BD}', '\u{BE}', '\u{2153}', '\u{2154}', '\u{2155}', '\u{2156}', '\u{2157}',
    '\u{2158}', '\u{2159}', '\u{215A}', '\u{215B}', '\u{215C}', '\u{215D}', '\u{215E}',
];

/// Markers the scanner classifies as PERCENT (`%` and the per-mille sign).
pub const PERCENT_MARKERS: &[char] = &['%', '\u{2030}'];

/// Prosodic punctuation: passes through untouched and is never a SYMBOL candidate.
pub const PROSODIC_PUNCT: &[char] = &[
    '.', ',', ';', ':', '!', '?', '\'', '"', '\u{201C}', '\u{201D}', '\u{201E}', '\u{2018}',
    '\u{2019}', '\u{AB}', '\u{BB}', '(', ')', '[', ']', '{', '}', '-', '\u{2013}', '\u{2014}', '/',
    '\\', '\u{2026}', '\u{A0}',
];

/// Opening quotes/brackets that are transparent for sentence-start detection.
pub const OPENING_PUNCT: &[char] =
    &['"', '\u{201C}', '\u{2018}', '\'', '\u{201E}', '\u{AB}', '\u{BB}', '(', '[', '{'];

/// Closing quotes/brackets that may follow a sentence-final mark.
pub const CLOSING_PUNCT: &[char] =
    &['"', '\u{201D}', '\u{2019}', '\'', '\u{201C}', '\u{BB}', '\u{AB}', ')', ']', '}'];

pub const SENTENCE_FINAL: &[char] = &['.', '!', '?'];

/// Signs accepted directly before a digit (U+2212 is always a minus).
pub const MINUS_SIGNS: &[char] = &['-', '\u{2212}'];
pub const PLUS_SIGN: char = '+';

/// Dashes that join the two ends of a RANGE.
pub const RANGE_DASHES: &[char] = &['-', '\u{2013}', '\u{2014}'];

/// Operators that make a spaced hyphen an operator instead of a range joiner.
pub const ROW_OPERATORS: &[char] = &['+', '-', '\u{2212}', '=', '\u{D7}', '/'];
pub const ROW_OPERATOR_TRIGGERS: &[char] = &['=', '+'];

/// True when `text` is exactly one character and that character is in `set`.
pub fn text_in(text: &str, set: &[char]) -> bool {
    let mut it = text.chars();
    match (it.next(), it.next()) {
        (Some(ch), None) => set.contains(&ch),
        _ => false,
    }
}

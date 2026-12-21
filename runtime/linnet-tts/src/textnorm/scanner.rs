//! Stage 2: scanner / `SpanFinder` (port of `textnorm/scanner.py`). Turns the token list into
//! typed spans.
//!
//! One left-to-right pass. At every non-space token each class matcher is tried in the fixed
//! order below; the **longest** match wins and, for equal length, the class listed first. A
//! span is taken once; scanning resumes after it. The RANGE combinator is a separate second
//! pass (`ranges.rs`).
//!
//! Class order:
//!
//! ```text
//! ELECTRONIC > TELEPHONE > DATE > TIME > VERSION > MONEY > PERCENT, MEASURE > FRACTION-glyph
//! > YEAR / ENUMERATOR / ORDINAL / DECIMAL / IDENTIFIER / CARDINAL / DIGITS (the number stage)
//! > IDENTIFIER (letters first) > SYMBOL
//! ```
//!
//! Letters never form spans on their own (acronyms and words pass through). All language
//! knowledge comes from the tables and the [`LangHooks`]; nothing here tests the language code.
//!
//! [`SpanFinder`] holds the per-language configuration only; every call to [`SpanFinder::find`]
//! runs on a private [`Pass`] object (the `_Pass` of the reference), so one finder may be used
//! from several threads. The pass precomputes, in linear time, everything a matcher would
//! otherwise have to re-walk: the digit-group chains, the hyphen and dot chains, the arithmetic
//! rows and the features of every non-space run. Method names follow the reference without the
//! leading underscore (`_match_date` -> `match_date`).

use std::collections::{HashMap, HashSet};

use super::classes::*;
use super::data::{DateOrder, DayMarker, Lexicon, Patterns};
use super::lang::{DotContext, LangHooks, SpanContext};
use super::tokens::{fold, is_ascii_digit, is_upper, is_upper_letter, Token, TokenKind};

pub const NBSP: char = '\u{00A0}';

/// Tokens examined to the left of a span when collecting `SpanContext.left`.
pub const LEFT_WINDOW: usize = 12;
/// Whitespace-delimited chunks kept in `SpanContext.right` and the character cap of that text.
pub const RIGHT_WORDS: usize = 3;
pub const RIGHT_CHARS: usize = 256;

/// Punctuation skipped when collecting the words to the left of a span.
const LEFT_SKIP: &[char] = &[
    ',', ';', ':', '"', '\u{201C}', '\u{201D}', '\u{201E}', '\u{2018}', '\u{2019}', '\'', '\u{AB}',
    '\u{BB}', '(', ')', '[', ']', '{', '}', '-', '\u{2013}', '\u{2014}', '/', '\\', ' ',
];

/// Characters that may end an electronic run without belonging to it.
const RUN_TRAILERS: &[char] = &['.', ',', ';', ':', '!', '?', ')', '"', '\u{201D}', '\u{2019}', '\''];

/// Separators accepted between telephone groups.
const TEL_SEPARATORS: &[char] = &[' ', '-', '.', '/', '(', ')'];

/// Punctuation accepted before a sign (`(-5`) besides a space or the start of the text.
const SIGN_PRECEDERS: &[char] = OPENING_PUNCT;

fn find_space(text: &[char], from: usize, stop: usize) -> Option<usize> {
    (from..stop).find(|&q| text[q] == ' ')
}

/// The `right` context of a span ending at token index `end`: the first [`RIGHT_WORDS`]
/// whitespace-delimited chunks of the rest of the **input line**, leading spaces removed, at
/// most [`RIGHT_CHARS`] characters. `""` at the end of the input or when the next token begins
/// a new input line (a line break is a boundary like the end of the text).
///
/// `line_starts` are the sorted offsets in `text` at which input lines begin.
pub fn right_text(text: &[char], tokens: &[Token], line_starts: &[usize], end: usize) -> String {
    let n = tokens.len();
    let mut k = end;
    while k < n && tokens[k].kind == TokenKind::Space {
        k += 1;
    }
    if k >= n {
        return String::new();
    }
    let start = tokens[k].start;
    let idx = line_starts.partition_point(|&s| s < start);
    if idx < line_starts.len() && line_starts[idx] == start {
        return String::new();
    }
    let mut stop = if idx < line_starts.len() { line_starts[idx] } else { text.len() };
    stop = stop.min(start + RIGHT_CHARS);
    let mut p = start;
    let mut q = start;
    for _ in 0..RIGHT_WORDS {
        match find_space(text, p, stop) {
            None => return text[start..stop].iter().collect(),
            Some(found) => {
                q = found;
                p = found + 1;
            }
        }
    }
    text[start..q].iter().collect()
}

/// Up to two words before token `start`, nearest first, taken from the [`LEFT_WINDOW`] tokens
/// before it. A word is a letter run with an attached trailing `.` when present (`"Nr."`), or
/// a stand-alone symbol token (`"#"`); separators (`, ; :` quotes, brackets, dashes, slashes)
/// and digit runs are skipped.
///
/// Reference implementation (a plain backward walk); the scanner pass computes the same words
/// through its precomputed `prev_word` chain.
pub fn left_words(tokens: &[Token], start: usize) -> Vec<String> {
    let mut words = Vec::new();
    let floor = start.saturating_sub(LEFT_WINDOW);
    let mut k = start;
    while k > floor && words.len() < 2 {
        k -= 1;
        let t = &tokens[k];
        if t.kind == TokenKind::Space || t.kind == TokenKind::Digit {
            continue;
        }
        if t.kind == TokenKind::Letter {
            words.push(t.text.clone());
            continue;
        }
        // punctuation
        if t.text == "." && k >= 1 && tokens[k - 1].kind == TokenKind::Letter {
            words.push(format!("{}.", tokens[k - 1].text));
            k -= 1; // the letter run before the dot is part of the word
            continue;
        }
        if text_in(&t.text, LEFT_SKIP) || t.text == "." {
            continue;
        }
        words.push(t.text.clone());
    }
    words
}

/// A typed span: token range `start..end`, its record, context and the consumed-dot flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    /// First token index (inclusive).
    pub start: usize,
    /// Token index after the span (exclusive).
    pub end: usize,
    pub record: Record,
    pub ctx: SpanContext,
    /// The span swallowed a dot that the consumed-dot rule may restore.
    pub consumed_dot: bool,
}

struct Match {
    end: usize,
    record: Record,
    consumed_dot: bool,
}

impl Match {
    fn new(end: usize, record: Record) -> Self {
        Match { end, record, consumed_dot: false }
    }
    fn dot(end: usize, record: Record, consumed_dot: bool) -> Self {
        Match { end, record, consumed_dot }
    }
}

/// Keep `candidate` when it is strictly longer than `best` (ties go to the earlier class).
fn better(best: &mut Option<Match>, candidate: Option<Match>) {
    if let Some(m) = candidate {
        if best.as_ref().is_none_or(|b| m.end > b.end) {
            *best = Some(m);
        }
    }
}

#[derive(Clone)]
struct NumParse {
    num: Num,
    end: usize,
    /// The number exactly as written (sign excluded).
    text: String,
}

#[derive(Debug, Clone)]
struct ShapeGroup {
    min_len: usize,
    max_len: usize,
    /// Per position: a digit to match exactly or `d` for any.
    literal: Vec<char>,
}

#[derive(Debug, Clone)]
enum ShapeItem {
    Sep(char),
    Group(ShapeGroup),
}

/// `"(ddd) ddd-dddd"` -> `[Sep('('), Group, Sep(')'), Sep(' '), Group, Sep('-'), Group]`.
fn parse_shape(shape: &str) -> Vec<ShapeItem> {
    let chars: Vec<char> = shape.chars().collect();
    let mut items = Vec::new();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let ch = chars[i];
        if ch == 'd' || is_ascii_digit(ch) {
            let mut literal = Vec::new();
            let mut required = 0;
            while i < n && (chars[i] == 'd' || is_ascii_digit(chars[i])) {
                literal.push(chars[i]);
                i += 1;
                let optional = i < n && chars[i] == '?';
                if optional {
                    i += 1;
                } else {
                    required += 1;
                }
            }
            items.push(ShapeItem::Group(ShapeGroup { min_len: required, max_len: literal.len(), literal }));
        } else {
            items.push(ShapeItem::Sep(ch));
            i += 1;
        }
    }
    items
}

/// A set of surfaces plus every non-empty prefix of every surface (`_prefixes`): lets
/// [`Pass::match_surface`] stop as soon as the tokens read so far cannot begin any surface.
#[derive(Debug, Clone, Default)]
pub(crate) struct SurfaceSet {
    surfaces: HashSet<String>,
    prefixes: HashSet<String>,
}

impl SurfaceSet {
    fn new<'a>(surfaces: impl IntoIterator<Item = &'a str>) -> Self {
        let mut set = SurfaceSet::default();
        for s in surfaces {
            set.surfaces.insert(s.to_string());
            let mut prefix = String::new();
            for ch in s.chars() {
                prefix.push(ch);
                set.prefixes.insert(prefix.clone());
            }
        }
        set
    }

}

/// Per-language scanner configuration (read once from the tables) plus [`SpanFinder::find`].
pub struct SpanFinder {
    decimal_sep: String,
    group_seps: HashSet<String>,
    allow_space_group_sep: bool,
    allow_leading_decimal: bool,
    /// Punctuation that can begin a number-stage span: the apostrophe of `'90s`, the signs
    /// and (data flag) a leading decimal separator.
    number_starts: HashSet<String>,
    max_bare_cardinal: usize,
    max_grouped_cardinal: usize,
    dotted_min: usize,
    bare_window: (u32, u32),
    context_window: (u32, u32),
    non_year_operators: HashSet<String>,
    date_order: DateOrder,
    date_auto_swap: bool,
    date_seps: HashSet<String>,
    date_iso: bool,
    date_trailing_dot: bool,
    date_text_forms: HashSet<String>,
    date_day_marker: DayMarker,
    date_day_marker_required: bool,
    date_of_words: HashSet<String>,
    time_seps: HashSet<String>,
    time_dot_with_suffix: bool,
    time_suffix_words: HashSet<String>,
    /// Meridiem surface -> normalized value (the spoken form is the verbalizer's business).
    ampm: HashMap<String, AmPm>,
    ampm_max_tokens: usize,
    ampm_set: SurfaceSet,
    money_price_dash: bool,
    ordinal_suffixes: HashSet<String>,
    enumerator_min_lines: usize,
    tel_shapes: Vec<Vec<ShapeItem>>,
    /// Shapes indexed by their first item: a separator, or the length of a first digit group
    /// (one entry per accepted length). Values are indexes into `tel_shapes`, in file order.
    tel_shapes_by_sep: HashMap<char, Vec<usize>>,
    tel_shapes_by_len: HashMap<usize, Vec<usize>>,
    tel_trigger_min_digits: usize,
    tel_min_digits: usize,
    allcaps_space_glue: bool,
    version_prefixes: HashSet<String>,
    schemes: Vec<String>,
    host_prefixes: HashSet<String>,
    months: Vec<String>,
    month_abbr: HashMap<String, u32>,
    units: HashSet<String>,
    units_attached_only: HashSet<String>,
    units_spaced_only: HashSet<String>,
    unit_max_tokens: usize,
    unit_set: SurfaceSet,
    /// Currency surface -> (code, kind) with kind in {symbol, word, minor}.
    currency_surfaces: HashMap<String, (String, CurrencyKind)>,
    currency_decimal_words: HashMap<String, Option<HashSet<String>>>,
    currency_max_tokens: usize,
    currency_set: SurfaceSet,
    /// Scale surface -> (exp, standalone).
    scales: HashMap<String, (i32, bool)>,
    scale_set: SurfaceSet,
    /// Glyphs with any entry in `symbols` (context suffix stripped): spoken when stand-alone.
    symbol_glyphs: HashSet<String>,
    non_year_left: HashSet<String>,
    non_year_right: HashSet<String>,
    digits_triggers: HashSet<String>,
    tel_triggers: HashSet<String>,
    identifier_stoplist: HashSet<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CurrencyKind {
    Symbol,
    Word,
    Minor,
}

fn set_of<'a>(items: impl IntoIterator<Item = &'a String>) -> HashSet<String> {
    items.into_iter().cloned().collect()
}

fn folded_set<'a>(items: impl IntoIterator<Item = &'a String>) -> HashSet<String> {
    items.into_iter().map(|s| fold(s)).collect()
}

impl SpanFinder {
    pub fn new(p: &Patterns, lx: &Lexicon) -> Self {
        let num = &p.number;
        let group_seps = set_of(&num.group_seps);
        let mut number_starts: HashSet<String> = HashSet::new();
        number_starts.insert("'".to_string());
        number_starts.insert(PLUS_SIGN.to_string());
        for &m in MINUS_SIGNS {
            number_starts.insert(m.to_string());
        }
        if num.allow_leading_decimal_sep {
            number_starts.insert(num.decimal_sep.clone());
        }
        let mut ampm = HashMap::new();
        for (surface, value) in &lx.ampm {
            ampm.insert(surface.clone(), *value);
        }
        let tel_shapes: Vec<Vec<ShapeItem>> =
            p.telephone.shapes.iter().filter(|s| !s.is_empty()).map(|s| parse_shape(s)).collect();
        let mut tel_shapes_by_sep: HashMap<char, Vec<usize>> = HashMap::new();
        let mut tel_shapes_by_len: HashMap<usize, Vec<usize>> = HashMap::new();
        for (idx, shape) in tel_shapes.iter().enumerate() {
            match &shape[0] {
                ShapeItem::Sep(ch) => tel_shapes_by_sep.entry(*ch).or_default().push(idx),
                ShapeItem::Group(g) => {
                    for len in g.min_len..=g.max_len {
                        tel_shapes_by_len.entry(len).or_default().push(idx);
                    }
                }
            }
        }
        let mut month_abbr = HashMap::new();
        for (key, value) in &lx.month_abbr {
            month_abbr.insert(key.trim_end_matches('.').to_string(), *value);
        }
        let mut currency_surfaces = HashMap::new();
        let mut currency_decimal_words = HashMap::new();
        for (code, entry) in &lx.currencies {
            for s in &entry.symbols {
                currency_surfaces.insert(s.clone(), (code.clone(), CurrencyKind::Symbol));
            }
            for s in &entry.words {
                currency_surfaces.insert(s.clone(), (code.clone(), CurrencyKind::Word));
            }
            for s in &entry.minor_words {
                currency_surfaces.insert(s.clone(), (code.clone(), CurrencyKind::Minor));
            }
            currency_decimal_words.insert(code.clone(), entry.decimal_words.as_ref().map(set_of));
        }
        let mut scales = HashMap::new();
        for (surface, entry) in &lx.scales {
            scales.insert(surface.clone(), (entry.exp, entry.standalone));
        }
        let symbol_glyphs = lx.symbols.keys().map(|k| k.split('_').next().unwrap_or("").to_string()).collect();
        SpanFinder {
            decimal_sep: num.decimal_sep.clone(),
            allow_space_group_sep: num.allow_space_group_sep,
            allow_leading_decimal: num.allow_leading_decimal_sep,
            number_starts,
            max_bare_cardinal: num.max_bare_cardinal_digits,
            max_grouped_cardinal: num.max_grouped_cardinal_digits,
            dotted_min: num.dotted_min_components,
            bare_window: p.year.bare_window,
            context_window: p.year.context_window,
            non_year_operators: set_of(&p.year.non_year_operators),
            date_order: p.date.order,
            date_auto_swap: p.date.auto_swap,
            date_seps: set_of(&p.date.numeric_separators),
            date_iso: p.date.iso,
            date_trailing_dot: p.date.day_month_trailing_dot,
            date_text_forms: set_of(&p.date.text_forms),
            date_day_marker: p.date.day_marker,
            date_day_marker_required: p.date.day_marker_required,
            date_of_words: set_of(&p.date.of_words),
            time_seps: set_of(&p.time.separators),
            time_dot_with_suffix: p.time.dot_separator_with_suffix,
            time_suffix_words: set_of(&p.time.suffix_words),
            ampm_set: SurfaceSet::new(ampm.keys().map(String::as_str)),
            ampm,
            ampm_max_tokens: 4,
            money_price_dash: p.money.price_dash,
            ordinal_suffixes: folded_set(&p.ordinal.suffixes),
            enumerator_min_lines: p.enumerator_min_lines,
            tel_shapes,
            tel_shapes_by_sep,
            tel_shapes_by_len,
            tel_trigger_min_digits: p.telephone.trigger_min_digits,
            tel_min_digits: p.telephone.min_digits,
            allcaps_space_glue: p.identifier.allcaps_space_glue,
            version_prefixes: set_of(&p.version.prefixes),
            schemes: p.electronic.schemes_dropped.clone(),
            host_prefixes: folded_set(&p.electronic.host_prefixes),
            months: lx.months.clone(),
            month_abbr,
            units: lx.units.keys().cloned().collect(),
            units_attached_only: set_of(&lx.units_attached_only),
            units_spaced_only: set_of(&lx.units_spaced_only),
            unit_max_tokens: 5,
            unit_set: SurfaceSet::new(lx.units.keys().map(String::as_str)),
            currency_set: SurfaceSet::new(currency_surfaces.keys().map(String::as_str)),
            currency_surfaces,
            currency_decimal_words,
            currency_max_tokens: 3,
            scale_set: SurfaceSet::new(scales.keys().map(String::as_str)),
            scales,
            symbol_glyphs,
            non_year_left: folded_set(&lx.non_year_left),
            non_year_right: folded_set(&lx.non_year_right),
            digits_triggers: folded_set(&lx.digits_triggers_left),
            tel_triggers: folded_set(&lx.telephone_triggers),
            identifier_stoplist: set_of(&lx.identifier_stoplist),
            group_seps,
        }
    }

    /// Scan `tokens` (of the sanitized `text`) and return the typed spans in order.
    ///
    /// `line_starts` are the offsets in `text` at which input lines began. The spans do not
    /// overlap; every span carries the record for the verbalizer, its [`SpanContext`] and the
    /// `consumed_dot` flag for the reassembly stage. Re-entrant: all per-call state lives in a
    /// private pass object.
    pub fn find(&self, hooks: &dyn LangHooks, text: &[char], tokens: &[Token], line_starts: &[usize]) -> Vec<Span> {
        let mut sorted = line_starts.to_vec();
        sorted.sort_unstable();
        Pass::new(self, hooks, text, tokens, sorted).run()
    }
}

/// One scan over one text. Holds the per-call state and the matchers.
struct Pass<'a> {
    cfg: &'a SpanFinder,
    hooks: &'a dyn LangHooks,
    text: &'a [char],
    tokens: &'a [Token],
    line_starts: Vec<usize>,
    n: usize,
    n_enum_lines: usize,
    /// Words before the span start currently being matched (computed once per start).
    left_start: usize,
    left_cache: Vec<String>,
    left_known: bool,
    prev_word: Vec<Option<usize>>,
    /// Memoized `parse_number` results per token index (outer `None` = not computed yet).
    num_cache: Vec<Option<Option<NumParse>>>,
    /// Memoized `right_text` per span end.
    right_cache: Vec<Option<String>>,
    run_end: Vec<usize>,
    next_at: Vec<Option<usize>>,
    next_scheme: Vec<Option<usize>>,
    next_www: Vec<Option<usize>>,
    group_end: Vec<usize>,
    chain_end: Vec<usize>,
    chain_count: Vec<usize>,
    dotted_end: Vec<usize>,
    dotted_count: Vec<usize>,
    row_trigger: Vec<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StartKind {
    Digit,
    Letter,
    Punct,
    /// Punctuation that cannot begin a sign/apostrophe/decimal: the number stage is skipped.
    PunctOther,
}

impl<'a> Pass<'a> {
    fn new(cfg: &'a SpanFinder, hooks: &'a dyn LangHooks, text: &'a [char], tokens: &'a [Token], line_starts: Vec<usize>) -> Self {
        let n = tokens.len();
        let mut pass = Pass {
            cfg,
            hooks,
            text,
            tokens,
            line_starts,
            n,
            n_enum_lines: 0,
            left_start: 0,
            left_cache: Vec::new(),
            left_known: false,
            prev_word: Vec::new(),
            num_cache: vec![None; n],
            right_cache: vec![None; n + 1],
            run_end: vec![0; n],
            next_at: vec![None; n],
            next_scheme: vec![None; n],
            next_www: vec![None; n],
            group_end: Vec::new(),
            chain_end: Vec::new(),
            chain_count: Vec::new(),
            dotted_end: Vec::new(),
            dotted_count: Vec::new(),
            row_trigger: Vec::new(),
        };
        pass.n_enum_lines = pass.count_enum_lines();
        pass.prev_word = pass.precompute_prev_words();
        pass.precompute_runs();
        pass.group_end = pass.precompute_group_chains();
        pass.precompute_chains();
        pass.row_trigger = pass.precompute_rows();
        pass
    }

    // ------------------------------------------------------------------ driver

    fn run(&mut self) -> Vec<Span> {
        let mut spans = Vec::new();
        let n = self.n;
        let mut i = 0;
        while i < n {
            let tok = &self.tokens[i];
            if tok.kind == TokenKind::Space {
                i += 1;
                continue;
            }
            self.left_start = i;
            self.left_cache.clear();
            self.left_known = false;
            let kind = match tok.kind {
                TokenKind::Digit => StartKind::Digit,
                TokenKind::Letter => StartKind::Letter,
                TokenKind::Space => unreachable!(),
                TokenKind::Punct => {
                    if self.cfg.number_starts.contains(&tok.text) {
                        StartKind::Punct
                    } else {
                        StartKind::PunctOther
                    }
                }
            };
            let best = self.best_match(i, kind);
            match best {
                None => i += 1,
                Some(best) => {
                    let ctx = self.context(i, best.end);
                    spans.push(Span { start: i, end: best.end, record: best.record, ctx, consumed_dot: best.consumed_dot });
                    i = best.end;
                }
            }
        }
        spans
    }

    /// The class order of the module docs; every matcher guards its own first token, so the
    /// per-kind lists only skip matchers that could never start at that token kind.
    fn best_match(&mut self, i: usize, kind: StartKind) -> Option<Match> {
        let mut best = None;
        match kind {
            StartKind::Digit => {
                better(&mut best, self.match_electronic(i));
                better(&mut best, self.match_telephone(i));
                better(&mut best, self.match_date(i));
                better(&mut best, self.match_time(i));
                better(&mut best, self.match_version(i));
                better(&mut best, self.match_money(i));
                better(&mut best, self.match_percent(i));
                better(&mut best, self.match_measure(i));
                better(&mut best, self.match_number(i));
            }
            StartKind::Letter => {
                better(&mut best, self.match_electronic(i));
                better(&mut best, self.match_date(i));
                better(&mut best, self.match_version(i));
                better(&mut best, self.match_money(i));
                better(&mut best, self.match_identifier_letters(i));
                better(&mut best, self.match_symbol(i));
            }
            StartKind::Punct => {
                better(&mut best, self.match_electronic(i));
                better(&mut best, self.match_telephone(i));
                better(&mut best, self.match_money(i));
                better(&mut best, self.match_percent(i));
                better(&mut best, self.match_measure(i));
                better(&mut best, self.match_fraction_glyph(i));
                better(&mut best, self.match_number(i));
                better(&mut best, self.match_symbol(i));
            }
            StartKind::PunctOther => {
                better(&mut best, self.match_electronic(i));
                better(&mut best, self.match_telephone(i));
                better(&mut best, self.match_money(i));
                better(&mut best, self.match_fraction_glyph(i));
                better(&mut best, self.match_symbol(i));
            }
        }
        best
    }

    // ------------------------------------------------------------------ precomputed tables

    /// `prev_word[i]`: index of the nearest word token before `i` in the sense of
    /// [`left_words`] (a letter run, the dot of a dotted word, or a symbol), `None` when none.
    /// Lets [`Pass::left`] collect the two words in constant time.
    fn precompute_prev_words(&self) -> Vec<Option<usize>> {
        let tokens = self.tokens;
        let n = self.n;
        let mut out = vec![None; n + 1];
        let mut last = None;
        for i in 0..n {
            out[i] = last;
            let t = &tokens[i];
            match t.kind {
                TokenKind::Letter => last = Some(i),
                TokenKind::Punct => {
                    if t.text == "." {
                        if i >= 1 && tokens[i - 1].kind == TokenKind::Letter {
                            last = Some(i);
                        }
                    } else if !text_in(&t.text, LEFT_SKIP) {
                        last = Some(i);
                    }
                }
                _ => {}
            }
        }
        out[n] = last;
        out
    }

    fn word_at(&self, k: usize) -> String {
        let t = &self.tokens[k];
        if t.kind == TokenKind::Punct && t.text == "." {
            return format!("{}.", self.tokens[k - 1].text);
        }
        t.text.clone()
    }

    /// `group_end[k]`: for a separator token `k` that starts a run of `sep ddd` groups, the
    /// index after the last three-digit group of that run; `0` elsewhere.
    fn precompute_group_chains(&self) -> Vec<usize> {
        let tokens = self.tokens;
        let n = self.n;
        let mut out = vec![0; n + 2];
        let space_ok = self.cfg.allow_space_group_sep;
        for k in (0..n).rev() {
            let t = &tokens[k];
            let candidate = (t.kind == TokenKind::Punct && self.cfg.group_seps.contains(&t.text))
                || (space_ok && t.kind == TokenKind::Space);
            if !candidate {
                continue;
            }
            if self.is_group_sep(k)
                && self.is_digit(k + 1)
                && tokens[k + 1].text.len() == 3
                && !(t.kind == TokenKind::Space && self.opens_address(k + 1))
            {
                let nxt = if k + 2 < n { out[k + 2] } else { 0 };
                out[k] = if nxt != 0 { nxt } else { k + 2 };
            }
        }
        out
    }

    /// Does the run token `k` start a stretch with an ELECTRONIC feature (`://` or a user `@`)
    /// further on? A space-separated digit group or a telephone group must not swallow the
    /// head of such an address (`44 767://x`).
    fn opens_address(&self, k: usize) -> bool {
        k < self.n && (self.next_scheme[k].is_some() || self.next_at[k].is_some())
    }

    /// For a digit token `i`: the end of the hyphen chain `d-d-d...` and of the dotted chain
    /// `d.d.d...` starting there, each with its member count (`1` for a lone digit run).
    fn precompute_chains(&mut self) {
        let tokens = self.tokens;
        let n = self.n;
        let mut h_end = vec![0; n];
        let mut h_count = vec![0; n];
        let mut d_end = vec![0; n];
        let mut d_count = vec![0; n];
        for i in (0..n).rev() {
            if tokens[i].kind != TokenKind::Digit {
                continue;
            }
            h_end[i] = i + 1;
            d_end[i] = i + 1;
            h_count[i] = 1;
            d_count[i] = 1;
            if i + 2 < n && tokens[i + 1].kind == TokenKind::Punct && tokens[i + 2].kind == TokenKind::Digit {
                let sep = tokens[i + 1].text.as_str();
                if sep == "-" {
                    h_end[i] = h_end[i + 2];
                    h_count[i] = h_count[i + 2] + 1;
                } else if sep == "." {
                    d_end[i] = d_end[i + 2];
                    d_count[i] = d_count[i + 2] + 1;
                }
            }
        }
        self.chain_end = h_end;
        self.chain_count = h_count;
        self.dotted_end = d_end;
        self.dotted_count = d_count;
    }

    /// Arithmetic rows: a number followed by any number of `[space] operator [space] number`
    /// steps. Every token of a row is marked with whether the row contains `=` or `+` (then a
    /// spaced hyphen inside it is an operator, not a range joiner).
    fn precompute_rows(&mut self) -> Vec<bool> {
        let n = self.n;
        let mut out = vec![false; n];
        let mut i = 0;
        while i < n {
            if self.tokens[i].kind != TokenKind::Digit {
                i += 1;
                continue;
            }
            let start = i;
            let mut trigger = false;
            let mut k = self.number_end(i);
            loop {
                let mut j = k;
                if j < n && self.tokens[j].kind == TokenKind::Space {
                    j += 1;
                }
                if j < n && self.tokens[j].kind == TokenKind::Punct && text_in(&self.tokens[j].text, ROW_OPERATORS) {
                    let op = self.tokens[j].text.clone();
                    j += 1;
                    if j < n && self.tokens[j].kind == TokenKind::Space {
                        j += 1;
                    }
                    if j < n && self.tokens[j].kind == TokenKind::Digit {
                        if text_in(&op, ROW_OPERATOR_TRIGGERS) {
                            trigger = true;
                        }
                        k = self.number_end(j);
                        continue;
                    }
                }
                break;
            }
            if trigger {
                for flag in out.iter_mut().take(k).skip(start) {
                    *flag = true;
                }
            }
            i = k;
        }
        out
    }

    /// Per non-space run: the end trimmed of trailing prosodic punctuation and, for every
    /// token, the position of the next ELECTRONIC feature at or after it inside the run (`@`
    /// with letters/digits on both sides, `://` after a letter/digit, a host prefix such as
    /// `www.` after anything but a letter).
    fn precompute_runs(&mut self) {
        let tokens = self.tokens;
        let n = self.n;
        let mut a = 0;
        while a < n {
            if tokens[a].kind == TokenKind::Space {
                a += 1;
                continue;
            }
            let mut b = a;
            while b < n && tokens[b].kind != TokenKind::Space {
                b += 1;
            }
            let mut e = b;
            while e > a && tokens[e - 1].kind == TokenKind::Punct && text_in(&tokens[e - 1].text, RUN_TRAILERS) {
                e -= 1;
            }
            for slot in self.run_end.iter_mut().take(b).skip(a) {
                *slot = e;
            }
            // fast pre-check on the run's text: no candidate glyph, no features to locate
            let run_text: String = self.text[tokens[a].start..tokens[b - 1].end].iter().collect();
            let run_text = fold(&run_text);
            if !run_text.contains('@')
                && !run_text.contains("://")
                && !self.cfg.host_prefixes.iter().any(|prefix| run_text.contains(&format!("{prefix}.")))
            {
                a = b;
                continue;
            }
            let mut nxt_at = None;
            let mut nxt_scheme = None;
            let mut nxt_www = None;
            for p in (a..b).rev() {
                let t = &tokens[p];
                if t.kind == TokenKind::Punct
                    && t.text == "@"
                    && a < p
                    && p + 1 < e
                    && tokens[p - 1].kind != TokenKind::Punct
                    && tokens[p + 1].kind != TokenKind::Punct
                {
                    nxt_at = Some(p);
                }
                if t.kind == TokenKind::Punct
                    && t.text == ":"
                    && p > a
                    && p + 2 < e
                    && tokens[p + 1].text == "/"
                    && tokens[p + 2].text == "/"
                    && matches!(tokens[p - 1].kind, TokenKind::Letter | TokenKind::Digit)
                {
                    nxt_scheme = Some(p);
                }
                if t.kind == TokenKind::Letter
                    && self.cfg.host_prefixes.contains(&fold(&t.text))
                    && p + 2 < e
                    && tokens[p + 1].text == "."
                    && matches!(tokens[p + 2].kind, TokenKind::Letter | TokenKind::Digit)
                    && (p == a || tokens[p - 1].kind != TokenKind::Letter)
                {
                    nxt_www = Some(p);
                }
                self.next_at[p] = nxt_at;
                self.next_scheme[p] = nxt_scheme;
                self.next_www[p] = nxt_www;
            }
            a = b;
        }
    }

    fn number_end(&mut self, i: usize) -> usize {
        match self.parse_number(i) {
            Some(parsed) => parsed.end,
            None => i + 1,
        }
    }

    // ------------------------------------------------------------------ context helpers

    fn tok(&self, i: usize) -> Option<&'a Token> {
        self.tokens.get(i)
    }

    fn tt(&self, i: usize) -> &'a str {
        &self.tokens[i].text
    }

    fn is_digit(&self, i: usize) -> bool {
        i < self.n && self.tokens[i].kind == TokenKind::Digit
    }

    fn is_letter(&self, i: usize) -> bool {
        i < self.n && self.tokens[i].kind == TokenKind::Letter
    }

    fn is_space(&self, i: usize) -> bool {
        i < self.n && self.tokens[i].kind == TokenKind::Space
    }

    fn is_punct(&self, i: usize) -> bool {
        i < self.n && self.tokens[i].kind == TokenKind::Punct
    }

    fn is_punct_text(&self, i: usize, text: &str) -> bool {
        self.is_punct(i) && self.tokens[i].text == text
    }

    /// Punctuation token `i` whose text is one of `set`.
    fn is_punct_in(&self, i: usize, set: &[char]) -> bool {
        self.is_punct(i) && text_in(&self.tokens[i].text, set)
    }

    /// True when token `i` does not continue an alphanumeric run (end, space, punctuation).
    fn is_boundary(&self, i: usize) -> bool {
        if i >= self.n {
            return true;
        }
        matches!(self.tokens[i].kind, TokenKind::Space | TokenKind::Punct)
    }

    fn is_line_start(&self, offset: usize) -> bool {
        self.line_starts.binary_search(&offset).is_ok()
    }

    fn right_text(&mut self, end: usize) -> String {
        if let Some(cached) = &self.right_cache[end] {
            return cached.clone();
        }
        let computed = right_text(self.text, self.tokens, &self.line_starts, end);
        self.right_cache[end] = Some(computed.clone());
        computed
    }

    /// `SpanContext.left` of the span start being matched, computed on first use from the
    /// `prev_word` chain (same result as [`left_words`]).
    fn left(&mut self) -> Vec<String> {
        if !self.left_known {
            let start = self.left_start;
            let floor = start.saturating_sub(LEFT_WINDOW);
            let mut words = Vec::new();
            let mut k = self.prev_word[start];
            while let Some(idx) = k {
                if idx < floor || words.len() >= 2 {
                    break;
                }
                words.push(self.word_at(idx));
                // the dot of a dotted word stands for the letter run before it
                let t = &self.tokens[idx];
                k = if t.text == "." && t.kind == TokenKind::Punct { self.prev_word[idx - 1] } else { self.prev_word[idx] };
            }
            self.left_cache = words;
            self.left_known = true;
        }
        self.left_cache.clone()
    }

    fn context(&mut self, start: usize, end: usize) -> SpanContext {
        SpanContext {
            left: self.left(),
            right: self.right_text(end),
            line_start: self.is_line_start(self.tokens[start].start),
            n_enum_lines: self.n_enum_lines,
            range_end: false,
        }
    }

    fn case(&mut self, cls: Cls) -> Case {
        let left = self.left();
        self.hooks.case_hint(&left, cls)
    }

    fn count_enum_lines(&self) -> usize {
        let mut count = 0;
        for (i, t) in self.tokens.iter().enumerate() {
            if t.kind == TokenKind::Digit && self.is_line_start(t.start) && self.is_punct_text(i + 1, ".") {
                count += 1;
            }
        }
        count
    }

    fn prev_nonspace(&self, i: usize) -> Option<usize> {
        let mut k = i;
        while k > 0 {
            k -= 1;
            if self.tokens[k].kind != TokenKind::Space {
                return Some(k);
            }
        }
        None
    }

    fn next_nonspace(&self, i: usize) -> usize {
        let mut k = i;
        while k < self.n && self.tokens[k].kind == TokenKind::Space {
            k += 1;
        }
        k
    }

    /// Text of tokens `i .. i+count-1` (spaces included).
    fn concat(&self, i: usize, count: usize) -> String {
        self.tokens[i..i + count].iter().map(|t| t.text.as_str()).collect()
    }

    /// Cheap pre-check: token `k` exists and its text begins some surface.
    fn starts_surface(&self, k: usize, set: &SurfaceSet) -> bool {
        k < self.n && set.prefixes.contains(&self.tokens[k].text)
    }

    /// Longest surface from `set` spelled by consecutive tokens starting at `i`; the prefix
    /// set prunes the walk. Returns `(surface, end)`.
    fn match_surface(&self, i: usize, set: &SurfaceSet, max_tokens: usize, allow_space: bool) -> Option<(String, usize)> {
        let mut best = None;
        let mut text = String::new();
        let stop = self.n.min(i + max_tokens);
        for k in i..stop {
            let t = &self.tokens[k];
            if t.kind == TokenKind::Space && !allow_space {
                break;
            }
            text.push_str(&t.text);
            if !set.prefixes.contains(&text) {
                break;
            }
            if set.surfaces.contains(&text) {
                best = Some((text.clone(), k + 1));
            }
        }
        best
    }

    // ------------------------------------------------------------------ sign and number parsing

    /// A sign token directly before a digit/currency symbol, preceded by a space, the start of
    /// the text or an opening bracket/quote. Returns `(sign, next_index)`.
    fn parse_sign(&mut self, i: usize) -> (Sign, usize) {
        let t = match self.tok(i) {
            Some(t) if t.kind == TokenKind::Punct => t,
            _ => return (Sign::None, i),
        };
        if !text_in(&t.text, MINUS_SIGNS) && t.text != PLUS_SIGN.to_string() {
            return (Sign::None, i);
        }
        let nxt = match self.tok(i + 1) {
            Some(nxt) if nxt.kind != TokenKind::Space => nxt,
            _ => return (Sign::None, i),
        };
        if nxt.kind != TokenKind::Digit && !self.is_currency_symbol_at(i + 1) {
            return (Sign::None, i);
        }
        if t.text != "\u{2212}" && i >= 1 {
            let prev = &self.tokens[i - 1];
            if !(prev.kind == TokenKind::Space || (prev.kind == TokenKind::Punct && text_in(&prev.text, SIGN_PRECEDERS))) {
                return (Sign::None, i);
            }
        }
        let sign = if text_in(&t.text, MINUS_SIGNS) { Sign::Minus } else { Sign::Plus };
        (sign, i + 1)
    }

    fn is_currency_symbol_at(&self, i: usize) -> bool {
        self.currency_at(i, true).is_some()
    }

    /// Digits with optional valid group separators and an optional decimal part, all attached.
    /// The sign is handled by the caller. Memoized per token index.
    fn parse_number(&mut self, i: usize) -> Option<NumParse> {
        if !self.is_digit(i) {
            return None;
        }
        if let Some(cached) = &self.num_cache[i] {
            return cached.clone();
        }
        let parsed = self.parse_number_uncached(i);
        self.num_cache[i] = Some(Some(parsed.clone()));
        Some(parsed)
    }

    fn parse_number_uncached(&self, i: usize) -> NumParse {
        let head = self.tt(i);
        let mut j = i + 1;
        let mut digits = head.to_string();
        let mut grouped = false;
        if head.len() <= 3 {
            let end = self.group_end[j];
            if end != 0 {
                // a group separator followed by more digits would make the grouping invalid
                let tail_sep = self.is_group_sep(end) && self.is_digit(end + 1);
                if !tail_sep {
                    let mut t = j + 1;
                    while t < end {
                        digits.push_str(self.tt(t));
                        t += 2;
                    }
                    grouped = true;
                    j = end;
                }
            }
        }
        let mut frac = None;
        if self.is_punct_text(j, &self.cfg.decimal_sep) && self.is_digit(j + 1) {
            // a second decimal separator right after would make it a dotted/version form
            if !(self.is_punct_text(j + 2, &self.cfg.decimal_sep) && self.is_digit(j + 3)) {
                frac = Some(self.tt(j + 1).to_string());
                j += 2;
            }
        }
        let text = self.concat(i, j - i);
        let mut num = Num::new(&digits);
        num.frac = frac;
        num.grouped = grouped;
        NumParse { num, end: j, text }
    }

    /// Token `k` separates digit groups: a configured separator character, or (data flag
    /// `allow_space_group_sep`) a single space whose next token is a three-digit run that does
    /// not start a new input line and is not followed by a decimal part.
    fn is_group_sep(&self, k: usize) -> bool {
        let t = match self.tok(k) {
            Some(t) => t,
            None => return false,
        };
        if t.kind == TokenKind::Punct && self.cfg.group_seps.contains(&t.text) {
            return true;
        }
        if self.cfg.allow_space_group_sep && t.kind == TokenKind::Space && self.is_digit(k + 1) && self.tt(k + 1).len() == 3 {
            if self.is_line_start(self.tokens[k + 1].start) {
                return false;
            }
            if let Some(after) = self.tok(k + 2) {
                if after.kind == TokenKind::Punct && after.text == self.cfg.decimal_sep && self.is_digit(k + 3) {
                    return false;
                }
            }
            return true;
        }
        false
    }

    // ------------------------------------------------------------------ ELECTRONIC

    fn match_electronic(&mut self, i: usize) -> Option<Match> {
        let t = &self.tokens[i];
        if i >= 1 {
            let prev = &self.tokens[i - 1];
            if !(prev.kind == TokenKind::Space || (prev.kind == TokenKind::Punct && text_in(&prev.text, OPENING_PUNCT))) {
                // Inside a run the address may start right after a token another span has
                // taken: after a digit (`20www.x`, `20https://x`, `123456&www.x`) anything
                // goes; after a letter only at a punctuation token (`May&www.x`,
                // `2 pound.4://`, `8 Jahr:s://`), since a host prefix itself is never preceded
                // by a letter (`awww.x` is a word). Starting here keeps the output a fixed
                // point: the second pass would otherwise see the whole run as an address.
                if !(prev.kind == TokenKind::Digit || t.kind == TokenKind::Punct) {
                    return None;
                }
            }
        }
        let end = self.run_end[i];
        if end < i + 2 {
            return None;
        }
        let leading_at = t.kind == TokenKind::Punct
            && t.text == "@"
            && i + 1 < end
            && matches!(self.tokens[i + 1].kind, TokenKind::Letter | TokenKind::Digit);
        let has_at = leading_at || (i + 1 < end && self.next_at[i + 1].is_some());
        let has_scheme = i + 1 < end && self.next_scheme[i + 1].is_some();
        let starts_www = self.next_www[i].is_some();
        if !(has_at || has_scheme || starts_www) {
            return None;
        }
        let run_text = self.concat(i, end - i);
        let mut start = i;
        for scheme in &self.cfg.schemes {
            if run_text.starts_with(scheme.as_str()) {
                let scheme_len = scheme.chars().count();
                let mut consumed = 0;
                let mut k = i;
                while consumed < scheme_len && k < end {
                    consumed += self.tokens[k].text.chars().count();
                    k += 1;
                }
                start = k;
                break;
            }
        }
        if start >= end {
            return None;
        }
        // drop a trailing slash
        let mut stop = end;
        if self.tokens[stop - 1].kind == TokenKind::Punct && self.tokens[stop - 1].text == "/" {
            stop -= 1;
        }
        let parts: Vec<ElectronicPart> = self.tokens[start..stop]
            .iter()
            .map(|rt| {
                let kind = match rt.kind {
                    TokenKind::Letter => ElectronicPartKind::Word,
                    TokenKind::Digit => ElectronicPartKind::Digits,
                    _ => ElectronicPartKind::Punct,
                };
                ElectronicPart { kind, text: rt.text.clone() }
            })
            .collect();
        Some(Match::new(end, Record::Electronic(Electronic { parts, text: self.concat(start, stop - start) })))
    }

    // ------------------------------------------------------------------ TELEPHONE

    fn match_telephone(&mut self, i: usize) -> Option<Match> {
        let t = &self.tokens[i];
        if t.kind == TokenKind::Punct && t.text != "+" && t.text != "(" {
            return None;
        }
        let mut best = None;
        better(&mut best, self.tel_plus(i));
        better(&mut best, self.tel_shapes(i));
        better(&mut best, self.tel_leading_zero(i));
        better(&mut best, self.tel_trigger(i));
        best
    }

    /// Digit groups starting at token `i` separated by single telephone separators (a space,
    /// `-`, `.`, `/`) or written as `(0)`. Returns `(groups, separators, end)`.
    fn collect_groups(&self, i: usize, max_groups: usize) -> (Vec<String>, Vec<String>, usize) {
        let mut groups: Vec<String> = Vec::new();
        let mut seps: Vec<String> = Vec::new();
        let mut k = i;
        let mut end = i;
        let n = self.n;
        while k < n && groups.len() < max_groups {
            let (group_end, group) = if self.is_punct_text(k, "(") && self.is_digit(k + 1) && self.is_punct_text(k + 2, ")") {
                (k + 3, self.tt(k + 1).to_string())
            } else if self.is_digit(k) {
                (k + 1, self.tt(k).to_string())
            } else {
                break;
            };
            if !self.is_boundary(group_end) {
                break;
            }
            groups.push(group);
            end = group_end;
            // separator + another group?
            let sep = match self.tok(group_end) {
                Some(sep) => sep,
                None => break,
            };
            let follows = self.is_digit(group_end + 1) || (self.is_punct_text(group_end + 1, "(") && self.is_digit(group_end + 2));
            if text_in(&sep.text, TEL_SEPARATORS)
                && sep.text != "("
                && sep.text != ")"
                && follows
                && !(sep.kind == TokenKind::Space && self.opens_address(group_end + 1))
            {
                seps.push(sep.text.clone());
                k = group_end + 1;
            } else {
                break;
            }
        }
        if seps.len() >= groups.len() && !groups.is_empty() {
            seps.truncate(groups.len() - 1);
        }
        (groups, seps, end)
    }

    fn tel_plus(&mut self, i: usize) -> Option<Match> {
        if !self.is_punct_text(i, "+") || !self.is_digit(i + 1) {
            return None;
        }
        let cc = self.tt(i + 1).to_string();
        if cc.len() > 3 {
            return None;
        }
        let k = i + 2;
        if !(self.is_space(k) || (self.is_punct(k) && text_in(self.tt(k), TEL_SEPARATORS))) {
            return None;
        }
        let (groups, seps, end) = self.collect_groups(k + 1, 8);
        if groups.iter().map(String::len).sum::<usize>() < self.cfg.tel_min_digits {
            return None;
        }
        Some(Match::new(end, Record::Telephone(Telephone { groups, country_code: cc, separators: seps })))
    }

    fn tel_leading_zero(&mut self, i: usize) -> Option<Match> {
        if !self.is_digit(i) {
            return None;
        }
        let first = self.tt(i);
        if !(first.starts_with('0') && first.len() >= 3) {
            return None;
        }
        let (groups, seps, end) = self.collect_groups(i, 8);
        if groups.len() < 2 || groups.iter().map(String::len).sum::<usize>() < self.cfg.tel_min_digits {
            return None;
        }
        Some(Match::new(end, Record::Telephone(Telephone { groups, country_code: String::new(), separators: seps })))
    }

    fn tel_trigger(&mut self, i: usize) -> Option<Match> {
        if !self.is_digit(i) {
            return None;
        }
        if !self.has_left_trigger(i, &self.cfg.tel_triggers, 2) {
            return None;
        }
        let (groups, seps, end) = self.collect_groups(i, 8);
        if groups.is_empty() || groups.iter().map(String::len).sum::<usize>() < self.cfg.tel_trigger_min_digits {
            return None;
        }
        if groups.len() == 1 && groups[0].len() < self.cfg.tel_trigger_min_digits {
            return None;
        }
        Some(Match::new(end, Record::Telephone(Telephone { groups, country_code: String::new(), separators: seps })))
    }

    /// A word from `triggers` among the `max_words` words before token `i` (within the left
    /// window); a digit run or other punctuation in between ends the search.
    fn has_left_trigger(&self, i: usize, triggers: &HashSet<String>, max_words: usize) -> bool {
        if triggers.is_empty() {
            return false;
        }
        let mut words = 0;
        let floor = i.saturating_sub(LEFT_WINDOW);
        let mut k = i;
        while k > floor && words < max_words {
            k -= 1;
            let t = &self.tokens[k];
            if t.kind == TokenKind::Space || (t.kind == TokenKind::Punct && (text_in(&t.text, LEFT_SKIP) || t.text == ".")) {
                continue;
            }
            if t.kind == TokenKind::Letter {
                if triggers.contains(&fold(&t.text)) {
                    return true;
                }
                words += 1;
                continue;
            }
            return false;
        }
        false
    }

    fn tel_shapes(&mut self, i: usize) -> Option<Match> {
        if !(self.is_digit(i) || self.is_punct_text(i, "(")) {
            return None;
        }
        let t = &self.tokens[i];
        let candidates: Option<&Vec<usize>> = if t.kind == TokenKind::Digit {
            self.cfg.tel_shapes_by_len.get(&t.text.len())
        } else {
            t.text.chars().next().and_then(|ch| self.cfg.tel_shapes_by_sep.get(&ch))
        };
        let mut best = None;
        for &idx in candidates.into_iter().flatten() {
            let shape = &self.cfg.tel_shapes[idx];
            if let ShapeItem::Group(first) = &shape[0] {
                if first.literal[0] != 'd' && !t.text.starts_with(first.literal[0]) {
                    continue;
                }
            }
            better(&mut best, self.match_one_shape(i, shape));
        }
        best
    }

    fn match_one_shape(&self, i: usize, shape: &[ShapeItem]) -> Option<Match> {
        let mut k = i;
        let mut groups: Vec<String> = Vec::new();
        let mut seps: Vec<String> = Vec::new();
        for item in shape {
            let t = self.tok(k)?;
            match item {
                ShapeItem::Sep(sep) => {
                    if t.text != sep.to_string() {
                        return None;
                    }
                    if *sep != '(' && *sep != ')' && !groups.is_empty() {
                        seps.push(sep.to_string());
                    }
                    k += 1;
                }
                ShapeItem::Group(g) => {
                    let len = t.text.len();
                    if t.kind != TokenKind::Digit || !(g.min_len <= len && len <= g.max_len) {
                        return None;
                    }
                    for (pos, &lit) in g.literal.iter().take(len).enumerate() {
                        if lit != 'd' && t.text.as_bytes()[pos] != lit as u8 {
                            return None;
                        }
                    }
                    groups.push(t.text.clone());
                    k += 1;
                }
            }
        }
        if !self.is_boundary(k) || (self.is_punct(k) && text_in(self.tt(k), &['-', '/']) && self.is_digit(k + 1)) {
            return None;
        }
        seps.truncate(groups.len().saturating_sub(1));
        Some(Match::new(k, Record::Telephone(Telephone { groups, country_code: String::new(), separators: seps })))
    }

    // ------------------------------------------------------------------ DATE

    /// Month name or abbreviation at token `i`. Returns `(month, end, text_as_written)`.
    fn month_at(&self, i: usize) -> Option<(u32, usize, String)> {
        let t = self.tok(i)?;
        if t.kind != TokenKind::Letter {
            return None;
        }
        if let Some(pos) = self.cfg.months.iter().position(|m| *m == t.text) {
            return Some((pos as u32 + 1, i + 1, t.text.clone()));
        }
        if let Some(&month) = self.cfg.month_abbr.get(&t.text) {
            if self.is_punct_text(i + 1, ".") {
                return Some((month, i + 2, format!("{}.", t.text)));
            }
            return Some((month, i + 1, t.text.clone()));
        }
        None
    }

    fn match_date(&mut self, i: usize) -> Option<Match> {
        let mut best = None;
        better(&mut best, self.date_numeric(i));
        better(&mut best, self.date_trailing_dot(i));
        better(&mut best, self.date_month_first(i));
        better(&mut best, self.date_day_first(i));
        best
    }

    fn valid_dm(day: &str, month: &str) -> bool {
        let d = int(day);
        let m = int(month);
        (1..=31).contains(&d) && (1..=12).contains(&m)
    }

    fn date_numeric(&mut self, i: usize) -> Option<Match> {
        if !self.is_digit(i) {
            return None;
        }
        let a = self.tt(i).to_string();
        if !(self.is_punct(i + 1) && self.is_digit(i + 2) && self.is_punct(i + 3) && self.is_digit(i + 4)) {
            return None;
        }
        let sep = self.tt(i + 1).to_string();
        if self.tt(i + 3) != sep {
            return None;
        }
        let b = self.tt(i + 2).to_string();
        let c = self.tt(i + 4).to_string();
        let end = i + 5;
        // a fourth component means a dotted/version form, not a date
        if self.is_punct_text(end, &sep) && self.is_digit(end + 1) {
            return None;
        }
        if !self.is_boundary(end) {
            return None;
        }
        if self.cfg.date_iso && sep == "-" && a.len() == 4 && b.len() <= 2 && c.len() <= 2 {
            if Self::valid_dm(&c, &b) {
                return Some(Match::new(
                    end,
                    Record::Date(Date {
                        day: c,
                        month: int(&b) as u32,
                        year: Some(a),
                        form: DateForm::Numeric,
                        case: Case::None,
                        month_text: String::new(),
                        day_suffix: String::new(),
                    }),
                ));
            }
            return None;
        }
        if !self.cfg.date_seps.contains(&sep) {
            return None;
        }
        if a.len() > 2 || b.len() > 2 || !(c.len() == 2 || c.len() == 4) {
            return None;
        }
        let (first, second) = (a, b);
        let (day, month) = if self.cfg.date_order == DateOrder::Mdy {
            let (mut month, mut day) = (first.clone(), second.clone());
            if self.cfg.date_auto_swap && int(&first) > 12 && int(&second) <= 12 {
                month = second;
                day = first;
            }
            (day, month)
        } else {
            let (mut day, mut month) = (first.clone(), second.clone());
            if self.cfg.date_auto_swap && int(&second) > 12 && int(&first) <= 12 {
                day = second;
                month = first;
            }
            (day, month)
        };
        if !Self::valid_dm(&day, &month) {
            return None;
        }
        let case = self.case(Cls::Date);
        Some(Match::new(
            end,
            Record::Date(Date {
                day,
                month: int(&month) as u32,
                year: Some(c),
                form: DateForm::Numeric,
                case,
                month_text: String::new(),
                day_suffix: String::new(),
            }),
        ))
    }

    /// `dd.mm.` with the trailing dot (data flag).
    fn date_trailing_dot(&mut self, i: usize) -> Option<Match> {
        if !self.cfg.date_trailing_dot || !self.is_digit(i) {
            return None;
        }
        if !(self.is_punct_text(i + 1, ".") && self.is_digit(i + 2) && self.is_punct_text(i + 3, ".")) {
            return None;
        }
        let (a, b) = (self.tt(i).to_string(), self.tt(i + 2).to_string());
        if a.len() > 2 || b.len() > 2 || !Self::valid_dm(&a, &b) {
            return None;
        }
        let end = i + 4;
        let nxt = self.next_nonspace(end);
        if let Some(t) = self.tok(nxt) {
            if t.kind == TokenKind::Digit {
                return None;
            }
            if t.kind == TokenKind::Letter && self.cfg.time_suffix_words.contains(&t.text) {
                return None;
            }
            if self.match_surface(nxt, &self.cfg.currency_set, self.cfg.currency_max_tokens, false).is_some() {
                return None;
            }
        }
        let case = self.case(Cls::Date);
        Some(Match::dot(
            end,
            Record::Date(Date {
                day: a,
                month: int(&b) as u32,
                year: None,
                form: DateForm::Numeric,
                case,
                month_text: String::new(),
                day_suffix: ".".to_string(),
            }),
            true,
        ))
    }

    /// Optional `[,] YYYY` after a text date. Returns `(year, end)`.
    fn year_after(&self, k: usize, allow_comma: bool) -> Option<(String, usize)> {
        let mut j = k;
        if allow_comma && self.is_punct_text(j, ",") {
            j += 1;
        }
        if !self.is_space(j) {
            return None;
        }
        j += 1;
        if !self.is_digit(j) {
            return None;
        }
        let y = self.tt(j);
        if y.len() != 4 || !(self.cfg.context_window.0 as u64 <= int(y) && int(y) <= self.cfg.context_window.1 as u64) {
            return None;
        }
        if !self.is_boundary(j + 1)
            || (self.is_punct(j + 1)
                && (self.tt(j + 1) == self.cfg.decimal_sep || self.tt(j + 1) == ":" || self.tt(j + 1) == "/")
                && self.is_digit(j + 2))
        {
            return None;
        }
        Some((y.to_string(), j + 1))
    }

    /// A day number (1-31, at most two digits) with its optional attached marker. Returns
    /// `(day, marker, end)`.
    fn day_at(&self, k: usize) -> Option<(String, String, usize)> {
        if !self.is_digit(k) {
            return None;
        }
        let d = self.tt(k);
        if d.len() > 2 || !(1..=31).contains(&int(d)) {
            return None;
        }
        let mut end = k + 1;
        let mut marker = String::new();
        if self.is_letter(end) && !self.cfg.ordinal_suffixes.is_empty() && self.cfg.ordinal_suffixes.contains(&fold(self.tt(end))) {
            marker = self.tt(end).to_string();
            end += 1;
        }
        Some((d.to_string(), marker, end))
    }

    fn date_month_first(&mut self, i: usize) -> Option<Match> {
        if !self.cfg.date_text_forms.contains("month_day") {
            return None;
        }
        let (m, k, m_text) = self.month_at(i)?;
        if !self.is_space(k) {
            return None;
        }
        let (d, marker, mut end) = self.day_at(k + 1)?;
        if !self.is_boundary(end) {
            return None;
        }
        // `March 3.5` / `May 12:30` / `3/4`: not a day
        if self.is_punct(end) {
            let s = self.tt(end);
            if (text_in(s, &['.', ':', '/', '-', ',']) || s == self.cfg.decimal_sep) && self.is_digit(end + 1) {
                return None;
            }
        }
        let mut year = None;
        if let Some((y, e)) = self.year_after(end, true) {
            year = Some(y);
            end = e;
        }
        // the month abbreviation's dot can only end the span when nothing follows it
        let consumed_dot = m_text.ends_with('.') && end == k;
        let case = self.case(Cls::Date);
        Some(Match::dot(
            end,
            Record::Date(Date { day: d, month: m, year, form: DateForm::MonthDay, case, month_text: m_text, day_suffix: marker }),
            consumed_dot,
        ))
    }

    fn date_day_first(&mut self, i: usize) -> Option<Match> {
        if !self.cfg.date_text_forms.contains("day_month") {
            return None;
        }
        let (d, mut marker, mut k) = self.day_at(i)?;
        match self.cfg.date_day_marker {
            DayMarker::Dot => {
                if !self.is_punct_text(k, ".") {
                    return None;
                }
                marker = ".".to_string();
                k += 1;
            }
            DayMarker::OrdinalSuffix => {
                if self.cfg.date_day_marker_required && marker.is_empty() {
                    return None;
                }
            }
            DayMarker::None => {
                if !marker.is_empty() {
                    return None;
                }
            }
        }
        if !self.is_space(k) {
            return None;
        }
        k += 1;
        let mut form = DateForm::DayMonth;
        if self.is_letter(k)
            && self.cfg.date_of_words.contains(self.tt(k))
            && self.is_space(k + 1)
            && self.cfg.date_text_forms.contains("day_of_month")
        {
            form = DateForm::DayOfMonth;
            k += 2;
        }
        let (m, mut end, m_text) = self.month_at(k)?;
        if !self.is_boundary(end) {
            return None;
        }
        let month_end = end;
        let mut year = None;
        if let Some((y, e)) = self.year_after(end, false) {
            year = Some(y);
            end = e;
        }
        // `3 Jan.` / `3. Okt.`: the abbreviation's dot ends the span unless a year follows
        let consumed_dot = m_text.ends_with('.') && end == month_end;
        let case = self.case(Cls::Date);
        Some(Match::dot(
            end,
            Record::Date(Date { day: d, month: m, year, form, case, month_text: m_text, day_suffix: marker }),
            consumed_dot,
        ))
    }

    // ------------------------------------------------------------------ TIME

    /// `am`/`p.m.`... spelled by tokens from `k`. Returns `(normalized, surface, end)`.
    fn ampm_at(&self, k: usize) -> Option<(AmPm, String, usize)> {
        if self.cfg.ampm.is_empty() || !self.starts_surface(k, &self.cfg.ampm_set) {
            return None;
        }
        let (surface, end) = self.match_surface(k, &self.cfg.ampm_set, self.cfg.ampm_max_tokens, false)?;
        if !self.is_boundary(end) {
            return None;
        }
        Some((self.cfg.ampm[&surface], surface, end))
    }

    /// Optional am/pm or suffix word after a time core ending at `k`. Returns
    /// `(ampm, suffix_text, end, consumed_dot)`.
    fn time_suffix(&self, k: usize) -> Option<(Option<AmPm>, String, usize, bool)> {
        let mut j = k;
        if self.is_space(j) {
            j += 1;
        }
        if let Some((normalized, surface, end)) = self.ampm_at(j) {
            let dot = surface.ends_with('.');
            return Some((Some(normalized), surface, end, dot));
        }
        if self.is_letter(j) && self.cfg.time_suffix_words.contains(self.tt(j)) && self.is_boundary(j + 1) {
            return Some((None, self.tt(j).to_string(), j + 1, false));
        }
        None
    }

    fn valid_hour(h: &str, minute: Option<&str>) -> bool {
        if h.len() > 2 {
            return false;
        }
        let hv = int(h);
        if hv > 24 {
            return false;
        }
        if hv == 24 {
            if let Some(m) = minute {
                if int(m) != 0 {
                    return false;
                }
            }
        }
        true
    }

    fn match_time(&mut self, i: usize) -> Option<Match> {
        if !self.is_digit(i) {
            return None;
        }
        let h = self.tt(i).to_string();
        // h:mm[:ss]
        if self.is_punct(i + 1) && self.cfg.time_seps.contains(self.tt(i + 1)) && self.is_digit(i + 2) {
            let sep = self.tt(i + 1).to_string();
            let mm = self.tt(i + 2).to_string();
            if self.is_punct_text(i + 3, &sep) && self.is_digit(i + 4) && self.is_boundary(i + 5) {
                let ss = self.tt(i + 4).to_string();
                if mm.len() == 2 && ss.len() == 2 && int(&mm) <= 59 && int(&ss) <= 59 && h.len() <= 3 {
                    let mut time = Time::new(&h);
                    time.minute = Some(mm);
                    time.second = Some(ss);
                    time.duration = true;
                    return Some(Match::new(i + 5, Record::Time(time)));
                }
                return None;
            }
            if !self.is_boundary(i + 3) {
                return None;
            }
            if mm.len() == 2 && int(&mm) <= 59 && Self::valid_hour(&h, Some(&mm)) {
                let end = i + 3;
                if let Some((ampm, s_text, end, dot)) = self.time_suffix(end) {
                    let mut time = Time::new(&h);
                    time.minute = Some(mm);
                    time.ampm = ampm;
                    time.suffix_consumed = true;
                    time.suffix_text = s_text;
                    return Some(Match::dot(end, Record::Time(time), dot));
                }
                let mut time = Time::new(&h);
                time.minute = Some(mm);
                return Some(Match::new(end, Record::Time(time)));
            }
            if h.len() <= 3 && mm.len() <= 3 {
                return Some(Match::new(i + 3, Record::Score(Score { left: h, right: mm })));
            }
            return None;
        }
        // h.mm + suffix word
        if self.cfg.time_dot_with_suffix && self.is_punct_text(i + 1, ".") && self.is_digit(i + 2) && self.is_boundary(i + 3) {
            let mm = self.tt(i + 2).to_string();
            if mm.len() == 2 && int(&mm) <= 59 && Self::valid_hour(&h, Some(&mm)) {
                let mut j = i + 3;
                if self.is_space(j) {
                    j += 1;
                }
                if self.is_letter(j) && self.cfg.time_suffix_words.contains(self.tt(j)) && self.is_boundary(j + 1) {
                    let mut time = Time::new(&h);
                    time.minute = Some(mm);
                    time.suffix_consumed = true;
                    time.suffix_text = self.tt(j).to_string();
                    return Some(Match::new(j + 1, Record::Time(time)));
                }
            }
        }
        // h + am/pm or h + suffix word
        if Self::valid_hour(&h, None) && !self.is_digit(i + 1) {
            if let Some((ampm, s_text, end, dot)) = self.time_suffix(i + 1) {
                let mut time = Time::new(&h);
                time.ampm = ampm;
                time.suffix_consumed = true;
                time.suffix_text = s_text;
                return Some(Match::dot(end, Record::Time(time), dot));
            }
        }
        None
    }

    // ------------------------------------------------------------------ VERSION / dotted

    fn match_version(&mut self, i: usize) -> Option<Match> {
        let mut prefix = String::new();
        let mut k = i;
        if self.is_letter(i) && self.cfg.version_prefixes.contains(self.tt(i)) && self.is_digit(i + 1) {
            prefix = self.tt(i).to_string();
            k = i + 1;
        }
        if !self.is_digit(k) {
            return None;
        }
        let j = self.dotted_end[k];
        let count = self.dotted_count[k];
        if !self.is_boundary(j) {
            return None;
        }
        let comps: Vec<String> = (k..j).step_by(2).map(|t| self.tt(t).to_string()).collect();
        if !prefix.is_empty() {
            return Some(Match::new(j, Record::Version(Version { components: comps, prefix })));
        }
        if count < self.cfg.dotted_min {
            return None;
        }
        if self.cfg.group_seps.contains(".") && comps[0].len() <= 3 && comps[1..].iter().all(|c| c.len() == 3) {
            return None; // a valid thousands grouping
        }
        if self.cfg.decimal_sep == "." && comps.len() == 2 {
            return None; // plain decimal
        }
        Some(Match::new(j, Record::Version(Version { components: comps, prefix: String::new() })))
    }

    // ------------------------------------------------------------------ MONEY

    /// Scale abbreviation/word at `k`. Returns `(exp, surface, end)`.
    fn scale_at(&self, k: usize) -> Option<(i32, String, usize)> {
        if self.cfg.scales.is_empty() || !self.starts_surface(k, &self.cfg.scale_set) {
            return None;
        }
        let (surface, end) = self.match_surface(k, &self.cfg.scale_set, 3, false)?;
        if !self.is_boundary(end) {
            return None;
        }
        Some((self.cfg.scales[&surface].0, surface, end))
    }

    /// Currency surface at `k`. Returns `(code, kind, surface, end)`. A prefix symbol may be
    /// glued to the digits (`$5`); any other surface must end at a boundary.
    fn currency_at(&self, k: usize, prefix: bool) -> Option<(String, CurrencyKind, String, usize)> {
        if !self.starts_surface(k, &self.cfg.currency_set) {
            return None;
        }
        let (surface, end) = self.match_surface(k, &self.cfg.currency_set, self.cfg.currency_max_tokens, false)?;
        let (code, kind) = self.cfg.currency_surfaces[&surface].clone();
        if prefix {
            if kind != CurrencyKind::Symbol {
                return None;
            }
            if !(self.is_boundary(end) || self.is_digit(end)) {
                return None;
            }
            // a code (letters) must not be glued to the digits: `EUR5` is not money here
            if self.is_digit(end) && self.is_letter(end - 1) {
                return None;
            }
        } else if !self.is_boundary(end) {
            return None;
        }
        Some((code, kind, surface, end))
    }

    fn match_money(&mut self, i: usize) -> Option<Match> {
        let t = &self.tokens[i];
        if t.kind == TokenKind::Punct && !self.cfg.number_starts.contains(&t.text) && !self.cfg.currency_set.prefixes.contains(&t.text) {
            return None;
        }
        let (sign, k) = self.parse_sign(i);
        let mut best = None;
        better(&mut best, self.money_prefix(k, sign));
        better(&mut best, self.money_suffix(k, sign));
        best
    }

    fn money_prefix(&mut self, k: usize, sign: Sign) -> Option<Match> {
        let (code, _, surface, mut j) = self.currency_at(k, true)?;
        let mut sign = sign;
        if self.is_space(j) {
            j += 1;
        }
        if sign == Sign::None {
            let (inner_sign, j2) = self.parse_sign(j);
            if inner_sign != Sign::None {
                sign = inner_sign;
                j = j2;
            }
        }
        let parsed = self.parse_number(j)?;
        let mut num = parsed.num;
        let mut end = parsed.end;
        let (exp, scale_text, end2) = self.optional_scale(end);
        end = end2;
        if let Some(exp) = exp {
            num.scale_exp = Some(exp);
            num.scale_text = scale_text;
        }
        // a redundant currency word after the amount (`$5 dollars`)
        if self.is_space(end) {
            if let Some((wcode, wkind, _, wend)) = self.currency_at(end + 1, false) {
                if wcode == code && matches!(wkind, CurrencyKind::Word | CurrencyKind::Minor) {
                    end = wend;
                }
            }
        }
        let num = signed(num, sign);
        let case = self.case(Cls::Money);
        Some(Match::new(
            end,
            Record::Money(Money { value: num, currency: code, position: Position::Prefix, marker: surface, minor_only: false, case }),
        ))
    }

    /// Attached (`$5k`) or spaced (`$4 million`, `1 Mio.`) scale after a number.
    fn optional_scale(&self, end: usize) -> (Option<i32>, String, usize) {
        if let Some(sc) = self.scale_at(end) {
            if self.is_letter(end) {
                return (Some(sc.0), sc.1, sc.2);
            }
        }
        if self.is_space(end) {
            if let Some(sc) = self.scale_at(end + 1) {
                return (Some(sc.0), sc.1, sc.2);
            }
        }
        (None, String::new(), end)
    }

    fn money_suffix(&mut self, k: usize, sign: Sign) -> Option<Match> {
        let parsed = self.parse_number(k)?;
        let mut num = signed(parsed.num, sign);
        let mut end = parsed.end;
        let mut dot_consumed = false;
        // `5,- €` price dash
        if self.cfg.money_price_dash
            && num.frac.is_none()
            && self.is_punct_text(end, &self.cfg.decimal_sep)
            && self.is_punct(end + 1)
            && text_in(self.tt(end + 1), &['-', '\u{2013}', '\u{2014}'])
        {
            end += 2;
        }
        let (exp, scale_text, end2) = self.optional_scale(end);
        if let Some(exp) = exp {
            num.scale_exp = Some(exp);
            num.scale_text = scale_text.clone();
            dot_consumed = scale_text.ends_with('.');
            end = end2;
        }
        let mut j = end;
        if self.is_space(j) {
            j += 1;
        }
        let cur = self.currency_at(j, false);
        let (code, kind, surface, cend) = match cur {
            Some(cur) => cur,
            None => {
                if exp.is_some() && self.cfg.scales[&scale_text].1 {
                    let record = if num.frac.is_some() { Record::Decimal(Decimal { value: num }) } else { Record::Cardinal(Cardinal::new(num)) };
                    return Some(Match::dot(end, record, dot_consumed));
                }
                return None;
            }
        };
        if num.frac.is_some() && matches!(kind, CurrencyKind::Word | CurrencyKind::Minor) {
            if let Some(Some(allowed)) = self.cfg.currency_decimal_words.get(&code) {
                if !allowed.contains(&surface) {
                    return None;
                }
            }
        }
        let case = self.case(Cls::Money);
        let record = Money {
            value: num,
            currency: code,
            position: Position::Suffix,
            marker: surface.clone(),
            minor_only: kind == CurrencyKind::Minor,
            case,
        };
        // `8 Ct.`: a dotted currency abbreviation ends the span with its dot
        Some(Match::dot(cend, Record::Money(record), surface.ends_with('.')))
    }

    // ------------------------------------------------------------------ PERCENT

    fn match_percent(&mut self, i: usize) -> Option<Match> {
        let (sign, k) = self.parse_sign(i);
        let parsed = self.parse_number(k)?;
        let mut j = parsed.end;
        let mut spaced = false;
        if self.is_space(j) {
            j += 1;
            spaced = true;
        }
        if !self.is_punct_in(j, PERCENT_MARKERS) {
            return None;
        }
        let marker = self.tt(j).to_string();
        let num = signed(parsed.num.clone(), sign);
        let end = j + 1;
        if !spaced && self.is_letter(end) {
            let (chain, chain_end) = self.letter_chain(end);
            let suffix = self.hooks.attached_suffix(&parsed.text, &marker, &chain);
            if suffix.kind == SuffixKind::Percent {
                return Some(Match::new(chain_end, Record::Suffixed(Suffixed { value: num, suffix, apostrophe: false })));
            }
            return None;
        }
        if !self.is_boundary(end) {
            return None;
        }
        Some(Match::new(end, Record::Percent(Percent { value: num, marker })))
    }

    // ------------------------------------------------------------------ MEASURE

    /// Longest unit key spelled by tokens from `k` (spaces inside keys allowed).
    fn unit_at(&self, k: usize) -> Option<(String, usize)> {
        if !self.starts_surface(k, &self.cfg.unit_set) {
            return None;
        }
        let (unit, end) = self.match_surface(k, &self.cfg.unit_set, self.cfg.unit_max_tokens, true)?;
        if self.is_letter(end) || self.is_digit(end) {
            return None;
        }
        Some((unit, end))
    }

    fn match_measure(&mut self, i: usize) -> Option<Match> {
        let (sign, k) = self.parse_sign(i);
        let parsed = self.parse_number(k)?;
        let num = signed(parsed.num, sign);
        let j = parsed.end;
        if !self.is_space(j) {
            if let Some((unit, end)) = self.unit_at(j) {
                if !self.cfg.units_spaced_only.contains(&unit) {
                    let case = self.case(Cls::Measure);
                    let dot = unit.ends_with('.');
                    return Some(Match::dot(end, Record::Measure(Measure { value: num, unit, glue: String::new(), case }), dot));
                }
            }
        } else if let Some((unit, end)) = self.unit_at(j + 1) {
            if !self.cfg.units_attached_only.contains(&unit) {
                let case = self.case(Cls::Measure);
                let dot = unit.ends_with('.');
                return Some(Match::dot(end, Record::Measure(Measure { value: num, unit, glue: " ".to_string(), case }), dot));
            }
        }
        None
    }

    // ------------------------------------------------------------------ FRACTION glyphs

    fn match_fraction_glyph(&mut self, i: usize) -> Option<Match> {
        if self.is_punct_in(i, FRACTION_GLYPHS) {
            return Some(self.glyph_match(i, None));
        }
        None
    }

    /// The fraction glyph at token `g` (`whole` is the number glued before it, if any) with an
    /// optional unit after it, attached or spaced, under the MEASURE rules (`2½ km`, `½ km`,
    /// `2½h`).
    fn glyph_match(&self, g: usize, whole: Option<Num>) -> Match {
        let glyph = self.tt(g).chars().next().expect("glyph token");
        let mut end = g + 1;
        let mut unit = String::new();
        let mut glue = " ".to_string();
        if self.is_space(end) {
            if let Some((u, e)) = self.unit_at(end + 1) {
                if !self.cfg.units_attached_only.contains(&u) {
                    unit = u;
                    end = e;
                }
            }
        } else if let Some((u, e)) = self.unit_at(end) {
            if !self.cfg.units_spaced_only.contains(&u) {
                unit = u;
                end = e;
                glue = String::new();
            }
        }
        let dot = unit.ends_with('.');
        Match::dot(end, Record::FractionGlyph(FractionGlyph { glyph, whole, unit, unit_glue: glue }), dot)
    }

    // ------------------------------------------------------------------ number stage

    /// Letters at `k` followed by any `-letters` continuation. The chain stops before a
    /// `-digit` step: `1990s-2000s`, `5kg-10kg` and `3-in-1` leave the second number to its
    /// own span (the RANGE pass or the reassembly joins them).
    fn letter_chain(&self, k: usize) -> (String, usize) {
        let mut text = self.tt(k).to_string();
        let mut end = k + 1;
        while self.is_punct_text(end, "-") && self.is_letter(end + 1) {
            text.push('-');
            text.push_str(self.tt(end + 1));
            end += 2;
        }
        (text, end)
    }

    fn match_number(&mut self, start: usize) -> Option<Match> {
        let mut i = start;
        let mut apostrophe = false;
        if self.is_punct_text(i, "'") && self.is_digit(i + 1) && self.tt(i + 1).len() == 2 && self.is_letter(i + 2) {
            let ok = match i.checked_sub(1).map(|p| &self.tokens[p]) {
                None => true,
                Some(prev) => {
                    prev.kind == TokenKind::Space
                        || (prev.kind == TokenKind::Punct && (text_in(&prev.text, OPENING_PUNCT) || text_in(&prev.text, RANGE_DASHES)))
                }
            };
            if ok {
                apostrophe = true;
                i += 1;
            }
        }
        if self.is_punct_text(i, &self.cfg.decimal_sep) && self.cfg.allow_leading_decimal && self.is_digit(i + 1) {
            let ok = match i.checked_sub(1).map(|p| &self.tokens[p]) {
                None => true,
                Some(prev) => prev.kind == TokenKind::Space || (prev.kind == TokenKind::Punct && text_in(&prev.text, OPENING_PUNCT)),
            };
            if ok && self.is_boundary(i + 2) && !(self.is_punct_text(i + 2, &self.cfg.decimal_sep) && self.is_digit(i + 3)) {
                let mut num = Num::new("");
                num.frac = Some(self.tt(i + 1).to_string());
                return Some(Match::new(i + 2, Record::Decimal(Decimal { value: num })));
            }
        }
        let (sign, k) = self.parse_sign(i);
        let parsed = self.parse_number(k)?;
        let num = signed(parsed.num.clone(), sign);
        let j = parsed.end;
        let left = self.left();

        // hyphen chain of three or more plain numbers
        if num.frac.is_none() && !num.grouped && sign == Sign::None && self.chain_count[k] >= 3 {
            let e = self.chain_end[k];
            if self.is_boundary(e) {
                let members: Vec<String> = (k..e).step_by(2).map(|t| self.tt(t).to_string()).collect();
                return Some(Match::new(e, Record::NumberChain(NumberChain { numbers: members })));
            }
        }

        // fraction glyph glued to the number: 2 1/2 written as a glyph
        if self.is_punct_in(j, FRACTION_GLYPHS) {
            return Some(self.glyph_match(j, Some(num)));
        }

        // attached letters (glue "") and hyphen chains (glue "-")
        if self.is_letter(j) {
            if apostrophe {
                return self.suffix_match(k, &parsed, num, "", j, &left, true);
            }
            // `4x4` / `1920x1080`: a letter operator between digits (data: non_year_operators)
            if self.cfg.non_year_operators.contains(self.tt(j)) && self.is_digit(j + 1) && num.frac.is_none() {
                let mut rec = Cardinal::new(num);
                rec.forced = true;
                return Some(Match::new(j, Record::Cardinal(rec)));
            }
            if self.cfg.ordinal_suffixes.contains(&fold(self.tt(j))) && self.is_boundary(j + 1) && num.frac.is_none() {
                let case = self.case(Cls::Ordinal);
                let suffix = self.tt(j).to_string();
                return Some(Match::new(j + 1, Record::Ordinal(Ordinal { value: num, case, date_day: false, suffix })));
            }
            return self.suffix_match(k, &parsed, num, "", j, &left, false);
        }
        if apostrophe {
            return None;
        }
        // `1990's`: apostrophe + letters at a boundary is offered to the hook as the chain "'s"
        if self.is_punct_text(j, "'") && self.is_letter(j + 1) && self.is_boundary(j + 2) {
            let chain = format!("'{}", self.tt(j + 1));
            let suffix = self.hooks.attached_suffix(&parsed.text, "", &chain);
            if matches!(suffix.kind, SuffixKind::Decade | SuffixKind::Plural) {
                return Some(Match::new(j + 2, Record::Suffixed(Suffixed { value: num, suffix, apostrophe: false })));
            }
        }
        if self.is_punct_text(j, "-") && self.is_letter(j + 1) {
            if let Some(m) = self.suffix_match(k, &parsed, num.clone(), "-", j + 1, &left, false) {
                return Some(m);
            }
        }

        // trailing dot: ordinal marker, enumerator or sentence end
        if num.frac.is_none() && self.is_punct_text(j, ".") && !self.is_digit(j + 1) {
            let right = self.right_text(j + 1);
            if !right.chars().next().is_some_and(is_ascii_digit) {
                let dot_ctx = DotContext {
                    line_start: self.is_line_start(self.tokens[k].start),
                    n_enum_lines: self.n_enum_lines,
                    enumerator_min_lines: self.cfg.enumerator_min_lines,
                };
                match self.hooks.dot_after_number(&left, &right, &dot_ctx) {
                    DotDecision::Ordinal => {
                        let case = self.case(Cls::Ordinal);
                        return Some(Match::dot(
                            j + 1,
                            Record::Ordinal(Ordinal { value: num, case, date_day: false, suffix: ".".to_string() }),
                            true,
                        ));
                    }
                    DotDecision::Enumerator => {
                        let one_form = self.one_form(&num, j);
                        return Some(Match::new(j, Record::Cardinal(Cardinal { value: num, one_form, forced: true })));
                    }
                    DotDecision::SentenceEnd => {}
                }
            }
        }

        let record = self.classify_bare(num, k, j, &left);
        Some(Match::new(j, record))
    }

    fn one_form(&mut self, num: &Num, end: usize) -> String {
        if num.is_one() {
            let right = self.right_text(end);
            return self.hooks.one_form(&right);
        }
        String::new()
    }

    /// A number with nothing attached: DIGITS / DECIMAL / YEAR / CARDINAL.
    fn classify_bare(&mut self, num: Num, k: usize, end: usize, left: &[String]) -> Record {
        if num.frac.is_some() {
            return Record::Decimal(Decimal { value: num });
        }
        let digits = num.digits.clone();
        if self.has_left_trigger(k, &self.cfg.digits_triggers, 1) {
            return Record::Digits(Digits { digits });
        }
        if digits.len() >= 2 && digits.starts_with('0') && !num.grouped {
            return Record::Digits(Digits { digits });
        }
        if !num.grouped && digits.len() > self.cfg.max_bare_cardinal {
            return Record::Digits(Digits { digits });
        }
        if num.grouped && digits.len() > self.cfg.max_grouped_cardinal {
            return Record::Digits(Digits { digits });
        }
        if digits.len() == 4 && !num.grouped && num.sign == Sign::None {
            let value = int(&digits) as u32;
            if self.non_year_signal(k, end, left) {
                let mut rec = Cardinal::new(num);
                rec.forced = true;
                return Record::Cardinal(rec);
            }
            if self.cfg.bare_window.0 <= value && value <= self.cfg.bare_window.1 {
                return Record::Year(Year { value: num });
            }
            if self.cfg.context_window.0 <= value && value <= self.cfg.context_window.1 {
                let right = self.right_text(end);
                if self.hooks.year_context(left, &right) {
                    return Record::Year(Year { value: num });
                }
            }
        }
        let one_form = self.one_form(&num, end);
        Record::Cardinal(Cardinal { value: num, one_form, forced: false })
    }

    fn non_year_signal(&self, k: usize, end: usize, left: &[String]) -> bool {
        if let Some(w) = left.first() {
            if self.cfg.non_year_left.contains(&fold(w)) || self.cfg.non_year_left.contains(&fold(w.trim_end_matches('.'))) {
                return true;
            }
        }
        if let Some(prev) = self.prev_nonspace(k) {
            if self.cfg.non_year_operators.contains(self.tt(prev)) {
                return true;
            }
        }
        let nxt = self.next_nonspace(end);
        if let Some(t) = self.tok(nxt) {
            if self.cfg.non_year_operators.contains(&t.text) {
                return true;
            }
            if t.kind == TokenKind::Letter && self.cfg.non_year_right.contains(&fold(&t.text)) {
                return true;
            }
            if t.kind == TokenKind::Punct && self.cfg.non_year_right.contains(&t.text) {
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn suffix_match(
        &mut self,
        k: usize,
        parsed: &NumParse,
        num: Num,
        glue: &str,
        chain_start: usize,
        left: &[String],
        apostrophe: bool,
    ) -> Option<Match> {
        let (chain, chain_end) = self.letter_chain(chain_start);
        let number_text = if apostrophe { format!("'{}", parsed.text) } else { parsed.text.clone() };
        let suffix = self.hooks.attached_suffix(&number_text, glue, &chain);
        match suffix.kind {
            SuffixKind::None => {
                if apostrophe || glue == "-" {
                    return None;
                }
                let record = self.classify_bare(num, k, parsed.end, left);
                Some(Match::new(parsed.end, record))
            }
            SuffixKind::Unit => {
                let unit = if suffix.unit.is_empty() { chain.clone() } else { suffix.unit.clone() };
                if self.cfg.units.contains(&unit) {
                    let case = self.case(Cls::Measure);
                    return Some(Match::new(chain_end, Record::Measure(Measure { value: num, unit, glue: glue.to_string(), case })));
                }
                Some(Match::new(chain_end, Record::Suffixed(Suffixed { value: num, suffix, apostrophe })))
            }
            SuffixKind::Ordinal => {
                let case = self.case(Cls::Ordinal);
                Some(Match::new(chain_end, Record::Ordinal(Ordinal { value: num, case, date_day: false, suffix: chain })))
            }
            SuffixKind::Scale => {
                let exp = match suffix.scale_exp {
                    Some(exp) => exp,
                    None => self.cfg.scales.get(&chain).map(|s| s.0).unwrap_or(0),
                };
                let mut scaled = num;
                scaled.scale_exp = Some(exp);
                scaled.scale_text = chain;
                let record = if scaled.frac.is_some() { Record::Decimal(Decimal { value: scaled }) } else { Record::Cardinal(Cardinal::new(scaled)) };
                Some(Match::new(chain_end, record))
            }
            SuffixKind::Identifier => {
                if num.frac.is_some() || num.grouped || num.sign != Sign::None || apostrophe {
                    // only a plain digit run can be the numeric part of an identifier
                    let record = self.classify_bare(num, k, parsed.end, left);
                    return Some(Match::new(parsed.end, record));
                }
                let mut parts = vec![IdentifierPart::new(IdentifierPartKind::Digits, &parsed.text)];
                parts.extend(self.chain_parts(chain_start, chain_end, glue));
                Some(Match::new(chain_end, Record::Identifier(Identifier { parts })))
            }
            SuffixKind::Decade | SuffixKind::Plural | SuffixKind::Percent | SuffixKind::Word | SuffixKind::Compound => {
                Some(Match::new(chain_end, Record::Suffixed(Suffixed { value: num, suffix, apostrophe })))
            }
        }
    }

    fn chain_parts(&self, chain_start: usize, chain_end: usize, glue: &str) -> Vec<IdentifierPart> {
        let mut parts = Vec::new();
        if !glue.is_empty() {
            parts.push(IdentifierPart::new(IdentifierPartKind::Glue, glue));
        }
        for t in &self.tokens[chain_start..chain_end] {
            if t.kind == TokenKind::Letter {
                parts.push(IdentifierPart::new(IdentifierPartKind::Letters, &t.text));
            } else {
                parts.push(IdentifierPart::new(IdentifierPartKind::Glue, &t.text));
            }
        }
        parts
    }

    // ------------------------------------------------------------------ IDENTIFIER (letters first)

    fn match_identifier_letters(&mut self, i: usize) -> Option<Match> {
        if !self.is_letter(i) || (i >= 1 && self.is_digit(i - 1)) {
            return None;
        }
        let letters = self.tt(i).to_string();
        // letters glued to digits: RTX3080, B2B, A4, MP3
        if self.is_digit(i + 1) {
            return self.identifier_run(i);
        }
        // LETTERS-digits: COVID-19, F-16, UTF-8 (the letter block must contain an upper-case letter)
        if self.is_punct_text(i + 1, "-") && self.is_digit(i + 2) && has_upper(&letters) {
            let mut end = i + 3;
            if self.is_letter(end) {
                return None;
            }
            if self.is_punct(end) {
                let s = self.tt(end);
                if (s == "." || s == "," || s == self.cfg.decimal_sep) && self.is_digit(end + 1) {
                    return None;
                }
            }
            let mut parts = vec![
                IdentifierPart::new(IdentifierPartKind::Letters, &letters),
                IdentifierPart::new(IdentifierPartKind::Glue, "-"),
                IdentifierPart::new(IdentifierPartKind::Digits, self.tt(i + 2)),
            ];
            while self.is_punct_text(end, "-") && self.is_letter(end + 1) {
                parts.push(IdentifierPart::new(IdentifierPartKind::Glue, "-"));
                parts.push(IdentifierPart::new(IdentifierPartKind::Letters, self.tt(end + 1)));
                end += 2;
            }
            if !self.is_boundary(end) {
                return None;
            }
            return Some(Match::new(end, Record::Identifier(Identifier { parts })));
        }
        // ALLCAPS block + space + plain digits (data flag)
        if self.cfg.allcaps_space_glue && is_upper(&letters) && self.is_space(i + 1) && self.is_digit(i + 2) {
            let folded = fold(&letters);
            if self.cfg.identifier_stoplist.contains(&letters) || self.cfg.digits_triggers.contains(&folded) || self.cfg.tel_triggers.contains(&folded) {
                return None;
            }
            if self.cfg.currency_surfaces.contains_key(&letters) || self.cfg.units.contains(&letters) || self.cfg.scales.contains_key(&letters) {
                return None;
            }
            let d = i + 2;
            let end = d + 1;
            if !self.is_boundary(end) {
                return None;
            }
            if let Some(nxt) = self.tok(end) {
                if nxt.kind == TokenKind::Punct {
                    if !text_in(&nxt.text, PROSODIC_PUNCT) && nxt.text != NBSP.to_string() {
                        return None;
                    }
                    if (nxt.text == self.cfg.decimal_sep || nxt.text == ":" || nxt.text == "." || nxt.text == "/") && self.is_digit(end + 1) {
                        return None;
                    }
                    if self.cfg.group_seps.contains(&nxt.text) && self.is_digit(end + 1) {
                        return None;
                    }
                }
            }
            let parts = vec![
                IdentifierPart::new(IdentifierPartKind::Letters, &letters),
                IdentifierPart::new(IdentifierPartKind::Glue, " "),
                IdentifierPart::new(IdentifierPartKind::Digits, self.tt(d)),
            ];
            return Some(Match::new(end, Record::Identifier(Identifier { parts })));
        }
        None
    }

    fn identifier_run(&self, i: usize) -> Option<Match> {
        let mut parts: Vec<IdentifierPart> = Vec::new();
        let mut k = i;
        let n = self.n;
        while k < n {
            let t = &self.tokens[k];
            match t.kind {
                TokenKind::Letter => {
                    parts.push(IdentifierPart::new(IdentifierPartKind::Letters, &t.text));
                    k += 1;
                }
                TokenKind::Digit => {
                    parts.push(IdentifierPart::new(IdentifierPartKind::Digits, &t.text));
                    k += 1;
                }
                TokenKind::Punct
                    if t.text == "-"
                        && self.is_letter(k + 1)
                        && parts.last().is_some_and(|p| p.kind != IdentifierPartKind::Glue) =>
                {
                    parts.push(IdentifierPart::new(IdentifierPartKind::Glue, "-"));
                    k += 1;
                }
                _ => break,
            }
        }
        if parts.last().is_some_and(|p| p.kind == IdentifierPartKind::Glue) {
            parts.pop();
            k -= 1;
        }
        // `A1.5`-like tails are left to the number rules
        if self.is_punct(k) {
            let s = self.tt(k);
            if (s == self.cfg.decimal_sep || s == "." || s == ":") && self.is_digit(k + 1) {
                return None;
            }
        }
        if !self.is_boundary(k) {
            return None;
        }
        if !parts.iter().any(|p| p.kind == IdentifierPartKind::Digits) {
            return None;
        }
        Some(Match::new(k, Record::Identifier(Identifier { parts })))
    }

    // ------------------------------------------------------------------ SYMBOL

    fn match_symbol(&mut self, i: usize) -> Option<Match> {
        let t = &self.tokens[i];
        if t.kind == TokenKind::Letter {
            // a letter operator between digits (`4x4`; data: non_year_operators)
            if self.cfg.non_year_operators.contains(&t.text) && i >= 1 && self.is_digit(i - 1) && self.is_digit(i + 1) {
                return Some(Match::new(i + 1, Record::Symbol(Symbol { glyph: t.text.clone(), context: SymbolContext::BetweenNumbers })));
            }
            return None;
        }
        if t.kind != TokenKind::Punct || t.text == NBSP.to_string() {
            return None;
        }
        let glyph = t.text.clone();
        if text_in(&glyph, PROSODIC_PUNCT) && glyph != "/" {
            return self.spaced_hyphen_operator(i);
        }
        if glyph == "#" {
            if self.is_digit(i + 1) {
                return Some(Match::new(i + 1, Record::Symbol(Symbol { glyph, context: SymbolContext::BeforeNumber })));
            }
            return None;
        }
        if glyph == "@" {
            if self.is_letter(i + 1) || self.is_digit(i + 1) {
                return Some(Match::new(i + 1, Record::Symbol(Symbol { glyph, context: SymbolContext::None })));
            }
            // `@½`, `@±0`, `@−`, `@%3`, `@-5`: what follows is spoken (a glyph with a
            // `symbols` entry, a fraction or percent glyph, a sign before a digit), so the `@`
            // must be as well, or the second pass would read it and break idempotence
            if let Some(nxt) = self.tok(i + 1) {
                if nxt.kind == TokenKind::Punct
                    && nxt.text != NBSP.to_string()
                    && (self.cfg.symbol_glyphs.contains(&nxt.text)
                        || text_in(&nxt.text, FRACTION_GLYPHS)
                        || text_in(&nxt.text, PERCENT_MARKERS)
                        || ((text_in(&nxt.text, MINUS_SIGNS) || nxt.text == PLUS_SIGN.to_string()) && self.is_digit(i + 2)))
                {
                    return Some(Match::new(i + 1, Record::Symbol(Symbol { glyph, context: SymbolContext::None })));
                }
            }
            return None;
        }
        if glyph == "/" {
            if i >= 1 && self.is_digit(i - 1) && self.is_digit(i + 1) {
                return Some(Match::new(i + 1, Record::Symbol(Symbol { glyph, context: SymbolContext::BetweenNumbers })));
            }
            return None;
        }
        if glyph == "\u{A7}" && self.is_punct_text(i + 1, "\u{A7}") {
            return Some(Match::new(i + 2, Record::Symbol(Symbol { glyph: "\u{A7}\u{A7}".to_string(), context: SymbolContext::None })));
        }
        let prev = self.prev_nonspace(i);
        let nxt = self.next_nonspace(i + 1);
        let prev_t = prev.and_then(|p| self.tok(p));
        let next_t = self.tok(nxt);
        let mut context = SymbolContext::None;
        if glyph == "\u{B2}" || glyph == "\u{B3}" {
            if i >= 1 && self.is_letter(i - 1) {
                context = SymbolContext::AfterLetter;
            } else if i >= 1 && self.is_digit(i - 1) {
                context = SymbolContext::AfterNumber;
            }
        } else if let (Some(p), Some(q)) = (prev_t, next_t) {
            if p.kind == TokenKind::Digit && q.kind == TokenKind::Digit {
                context = SymbolContext::BetweenNumbers;
            }
        }
        Some(Match::new(i + 1, Record::Symbol(Symbol { glyph, context })))
    }

    /// A spaced `-`/en dash between numbers inside an arithmetic row (`5 - 3 = 2`).
    fn spaced_hyphen_operator(&self, i: usize) -> Option<Match> {
        let t = &self.tokens[i];
        if t.text != "-" && t.text != "\u{2013}" {
            return None;
        }
        if !(i >= 2 && self.is_space(i - 1) && self.is_space(i + 1) && self.is_digit(i + 2) && self.is_digit(i - 2)) {
            return None;
        }
        if self.row_trigger[i] {
            return Some(Match::new(i + 1, Record::Symbol(Symbol { glyph: "\u{2212}".to_string(), context: SymbolContext::None })));
        }
        None
    }
}

fn signed(mut num: Num, sign: Sign) -> Num {
    if sign != Sign::None {
        num.sign = sign;
    }
    num
}

fn has_upper(text: &str) -> bool {
    text.chars().any(is_upper_letter)
}

/// `int(digits)` of the reference for a short ASCII digit string (every caller checks the
/// length first; saturates instead of overflowing on anything longer).
fn int(digits: &str) -> u64 {
    let mut value: u64 = 0;
    for ch in digits.chars() {
        let d = ch.to_digit(10).unwrap_or(0) as u64;
        value = value.saturating_mul(10).saturating_add(d);
    }
    value
}

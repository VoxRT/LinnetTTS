//! German `Verbalizer` (port of `textnorm/lang/de/verbalizer.py`): typed records -> words.
//!
//! Spelling of the numbers themselves lives in [`super::numbers`]; this module decides which
//! form each record class takes (ordinal endings by case, money minor units, unit forms,
//! decades, hyphen compounds, ...). Every method returns the span text only, without
//! surrounding punctuation, and never emits a digit.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::numbers::{Nat, NumberWords};
use super::{DeExtra, ScaleWord};
use crate::textnorm::classes::{
    Cardinal, Case, Date, Decimal, Digits, FractionGlyph, Identifier, IdentifierPartKind, Joiner,
    Measure, Money, Num, Ordinal, Percent, Range, Suffixed, SuffixKind, Time, Year,
};
use crate::textnorm::data::{Lexicon, Patterns, TwoDigitYear};
use crate::textnorm::lang::{SpanContext, Verbalizer};
use crate::textnorm::tokens::{capitalize_first, is_upper_letter, to_lower};
use crate::textnorm::TextNormError;

const ARTICLES: &[&str] = &["ein ", "eine ", "einem ", "einer "];

fn strip_article(form: &str) -> &str {
    for article in ARTICLES {
        if let Some(rest) = form.strip_prefix(article) {
            return rest;
        }
    }
    form
}

/// `forms[key]` of a currency entry: `None` for a missing key, `null` or `""` (the falsy
/// values of the reference's `forms.get(key) or ...`).
fn form<'a>(forms: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    match forms.get(key) {
        Some(serde_json::Value::String(s)) if !s.is_empty() => Some(s.as_str()),
        _ => None,
    }
}

/// `forms[key]` where the reference indexes directly (`""` when absent, which cannot happen
/// with the shipped tables).
fn form_req<'a>(forms: &'a serde_json::Value, key: &str) -> &'a str {
    form(forms, key).unwrap_or("")
}

pub struct GermanVerbalizer {
    patterns: Arc<Patterns>,
    lexicon: Arc<Lexicon>,
    words: NumberWords,
    percent_stem: String,
    two_digit_year: TwoDigitYear,
    two_digit_pivot: u64,
    one_dat: BTreeMap<String, String>,
    ordinal_default_ending: String,
    ordinal_date_default_ending: String,
    /// Currency symbol or word -> ISO code.
    currency_by_surface: HashMap<String, String>,
    decimal_word: String,
    time_word: String,
}

impl GermanVerbalizer {
    pub fn new(patterns: Arc<Patterns>, lexicon: Arc<Lexicon>) -> Result<Self, TextNormError> {
        let extra: DeExtra = lexicon.extra_as()?;
        let words = NumberWords::new(&extra);
        let mut currency_by_surface = HashMap::new();
        for (code, entry) in &lexicon.currencies {
            for s in entry.symbols.iter().chain(entry.words.iter()) {
                currency_by_surface.insert(s.clone(), code.clone());
            }
        }
        let decimal_word = lexicon.connective("decimal").to_string();
        let time_word = lexicon.connective("time").to_string();
        Ok(GermanVerbalizer {
            words,
            percent_stem: extra.percent_stem.clone(),
            two_digit_year: patterns.year.two_digit_year,
            two_digit_pivot: u64::from(patterns.year.two_digit_pivot),
            one_dat: extra.one_dat.clone(),
            ordinal_default_ending: extra.ordinal_default_ending.clone(),
            ordinal_date_default_ending: extra.ordinal_date_default_ending.clone(),
            currency_by_surface,
            decimal_word,
            time_word,
            patterns,
            lexicon,
        })
    }

    // -- shared helpers ----------------------------------------------------------------------

    fn sign(&self, num: &Num) -> String {
        self.sign_prefix(num.sign)
    }

    fn int(&self, num: &Num) -> Nat {
        Nat::parse(&num.digits)
    }

    fn is_plain_one(&self, num: &Num) -> bool {
        num.digits == "1" && num.frac.is_none() && num.scale_exp.is_none()
    }

    fn frac_words(&self, frac: &str) -> String {
        frac.chars().map(|ch| self.words.digit(ch).to_string()).collect::<Vec<_>>().join(" ")
    }

    fn scale(&self, exp: Option<i32>) -> Option<&ScaleWord> {
        exp.and_then(|e| self.words.scale_by_exp(e))
    }

    fn unit_forms(&self, unit: &str) -> (&str, &str) {
        match self.lexicon.units.get(unit) {
            Some((one, many)) => (one.as_str(), many.as_str()),
            None => ("", ""),
        }
    }

    /// Sign + integer or decimal + scale word; `one_word` overrides a plain 1.
    fn number(&self, num: &Num, lead_ein: bool, one_word: &str) -> String {
        if num.frac.is_some() {
            return self.sign(num) + &self.decimal_body(num);
        }
        let scale = self.scale(num.scale_exp);
        let n = self.int(num);
        if let Some(exp) = num.scale_exp {
            let scale = match scale {
                None => return self.sign(num) + &self.words.cardinal(&n.times_pow10(exp), lead_ein, true),
                Some(scale) => scale,
            };
            if n.is_one() {
                return self.sign(num) + &scale.one;
            }
            return format!("{}{} {}", self.sign(num), self.words.cardinal(&n, lead_ein, true), scale.many);
        }
        if n.is_one() {
            let one = if one_word.is_empty() { self.words.ones[1].as_str() } else { one_word };
            return self.sign(num) + one;
        }
        self.sign(num) + &self.words.cardinal(&n, lead_ein, true)
    }

    fn decimal_body(&self, num: &Num) -> String {
        let head = self.words.cardinal(&self.int(num), true, true);
        let frac = num.frac.as_deref().unwrap_or("");
        let mut text = format!("{head} {} {}", self.decimal_word, self.frac_words(frac));
        match self.scale(num.scale_exp) {
            Some(scale) => {
                text.push(' ');
                text.push_str(&scale.many);
            }
            None => {
                if num.scale_exp.is_some() {
                    text.push(' ');
                    text.push_str(&num.scale_text);
                }
            }
        }
        text
    }

    fn ordinal_word(&self, n: &Nat, case: Case, date_day: bool, lead_ein: bool) -> String {
        let ending = if date_day {
            match case {
                Case::Dat => "en",
                Case::Nom => "e",
                _ => self.ordinal_date_default_ending.as_str(),
            }
        } else {
            match case {
                Case::Dat => "en",
                Case::Ein => "es",
                _ => self.ordinal_default_ending.as_str(),
            }
        };
        self.words.ordinal_stem(n, lead_ein) + ending
    }

    /// Year of a date as written: four digits -> year reading; two digits follow the data
    /// flag `patterns.year.two_digit_year` (`expand` around the pivot, else cardinal).
    fn year_text(&self, text: &str) -> String {
        let len = text.chars().count();
        if len == 4 {
            return self.words.year(&Nat::parse(text));
        }
        if len == 2 && self.two_digit_year == TwoDigitYear::Expand {
            // two digits always fit
            let value = Nat::parse(text).small().unwrap_or(0);
            let century: u64 = if value <= self.two_digit_pivot { 2000 } else { 1900 };
            return self.words.year(&Nat::from_u64(century + value));
        }
        self.words.cardinal(&Nat::parse(text), true, true)
    }

    fn minor(&self, minor: u64, forms: &serde_json::Value) -> String {
        if minor == 1 {
            return form_req(forms, "minor_one").to_string();
        }
        format!("{} {}", self.words.cardinal(&Nat::from_u64(minor), true, true), form_req(forms, "minor_many"))
    }

    // -- codes (telephone and version use the `Verbalizer` defaults) ------------------------

    fn digit_block_plain(&self, block: &str) -> String {
        self.digit_block(block, &SpanContext::default())
    }

    fn compound_element(&self, element: &str, is_one: bool) -> String {
        if let Some((one, many)) = self.lexicon.units.get(element) {
            return if is_one { strip_article(one).to_string() } else { many.clone() };
        }
        if let Some(code) = self.currency_by_surface.get(element) {
            if let Some(entry) = self.lexicon.currencies.get(code) {
                let forms = &entry.forms;
                return if is_one {
                    strip_article(form_req(forms, "one")).to_string()
                } else {
                    form_req(forms, "many").to_string()
                };
            }
        }
        element.to_string()
    }
}

impl Verbalizer for GermanVerbalizer {
    fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    fn patterns(&self) -> &Patterns {
        &self.patterns
    }

    // -- numbers -----------------------------------------------------------------------------

    fn cardinal(&self, rec: &Cardinal, _ctx: &SpanContext) -> String {
        self.number(&rec.value, true, &rec.one_form)
    }

    fn ordinal(&self, rec: &Ordinal, _ctx: &SpanContext) -> String {
        self.sign(&rec.value) + &self.ordinal_word(&self.int(&rec.value), rec.case, rec.date_day, true)
    }

    fn decimal(&self, rec: &Decimal, _ctx: &SpanContext) -> String {
        self.sign(&rec.value) + &self.decimal_body(&rec.value)
    }

    fn year(&self, rec: &Year, _ctx: &SpanContext) -> String {
        self.sign(&rec.value) + &self.words.year(&self.int(&rec.value))
    }

    fn digits(&self, rec: &Digits, _ctx: &SpanContext) -> String {
        self.frac_words(&rec.digits)
    }

    // -- numbers with a unit -----------------------------------------------------------------

    fn percent(&self, rec: &Percent, _ctx: &SpanContext) -> String {
        let (one, many) = self.unit_forms(&rec.marker);
        if self.is_plain_one(&rec.value) {
            return self.sign(&rec.value) + one;
        }
        format!("{} {many}", self.number(&rec.value, true, ""))
    }

    fn money(&self, rec: &Money, _ctx: &SpanContext) -> String {
        let empty = serde_json::Value::Null;
        let forms = self.lexicon.currencies.get(&rec.currency).map(|e| &e.forms).unwrap_or(&empty);
        let num = &rec.value;
        let sign = self.sign(num);
        let many = form_req(forms, "many");
        if rec.minor_only {
            let minor = form(forms, "minor_many").unwrap_or(many);
            if self.is_plain_one(num) {
                return sign + form(forms, "minor_one").unwrap_or(form_req(forms, "one"));
            }
            return format!("{sign}{} {minor}", self.number(num, true, ""));
        }
        if num.scale_exp.is_some() {
            return format!("{sign}{} {many}", self.number(num, true, ""));
        }
        let frac = match &num.frac {
            None => {
                if self.is_plain_one(num) {
                    return sign + form_req(forms, "one");
                }
                return format!("{sign}{} {many}", self.words.cardinal(&self.int(num), true, true));
            }
            Some(frac) => frac,
        };
        let mut frac = frac.clone();
        if frac.chars().count() == 1 {
            frac.push('0');
        }
        if frac.chars().count() != 2 || form(forms, "minor_many").is_none() {
            return format!("{sign}{} {many}", self.decimal_body(num));
        }
        let whole = self.int(num);
        // exactly two digits here
        let minor = Nat::parse(&frac).small().unwrap_or(0);
        if whole.is_zero() {
            if minor == 0 {
                return format!("{sign}{} {many}", self.words.ones[0]);
            }
            return sign + &self.minor(minor, forms);
        }
        let head = if whole.is_one() {
            form_req(forms, "one").to_string()
        } else {
            format!("{} {many}", self.words.cardinal(&whole, true, true))
        };
        if minor == 0 {
            return sign + &head;
        }
        if minor < 10 {
            return format!("{sign}{head} {}", self.minor(minor, forms));
        }
        format!("{sign}{head} {}", self.words.cardinal(&Nat::from_u64(minor), true, true))
    }

    fn measure(&self, rec: &Measure, _ctx: &SpanContext) -> String {
        let (one, many) = self.unit_forms(&rec.unit);
        let num = &rec.value;
        if self.is_plain_one(num) {
            if rec.case == Case::Dat {
                if let Some(dat) = self.one_dat.get(&rec.unit) {
                    return self.sign(num) + dat;
                }
            }
            return self.sign(num) + one;
        }
        format!("{} {many}", self.number(num, true, ""))
    }

    // -- dates and times ---------------------------------------------------------------------

    fn date(&self, rec: &Date, _ctx: &SpanContext) -> String {
        let day = self.ordinal_word(&Nat::parse(&rec.day), rec.case, true, true);
        let month = self.lexicon.months.get((rec.month as usize).wrapping_sub(1)).map(String::as_str).unwrap_or("");
        let mut text = format!("{day} {month}");
        if let Some(year) = &rec.year {
            text.push(' ');
            text.push_str(&self.year_text(year));
        }
        text
    }

    fn time(&self, rec: &Time, _ctx: &SpanContext) -> String {
        if rec.duration {
            let mut parts: Vec<String> = Vec::new();
            let fields: [(Option<&str>, &str); 3] =
                [(Some(rec.hour.as_str()), "Stunden"), (rec.minute.as_deref(), "Minuten"), (rec.second.as_deref(), "Sekunden")];
            for (value, unit) in fields {
                let n = match value {
                    Some(v) if !v.is_empty() => Nat::parse(v),
                    _ => Nat::from_u64(0),
                };
                if n.is_zero() {
                    continue;
                }
                let (one, many) = self.unit_forms(unit);
                parts.push(if n.is_one() { one.to_string() } else { format!("{} {many}", self.words.cardinal(&n, true, true)) });
            }
            if parts.is_empty() {
                return format!("{} {}", self.words.ones[0], self.unit_forms("Sekunden").1);
            }
            return parts.join(" ");
        }
        let hour = Nat::parse(&rec.hour);
        let hour_word = if hour.is_one() { self.words.one_bound.clone() } else { self.words.cardinal(&hour, true, true) };
        let mut text = format!("{hour_word} {}", self.time_word);
        if let Some(minute) = &rec.minute {
            let m = Nat::parse(minute);
            if !m.is_zero() {
                text.push(' ');
                text.push_str(&self.words.cardinal(&m, true, true));
            }
        }
        text
    }

    // -- codes -------------------------------------------------------------------------------

    fn identifier(&self, rec: &Identifier, _ctx: &SpanContext) -> String {
        let mut out = String::new();
        let mut prev_kind: Option<IdentifierPartKind> = None;
        let mut pending_glue = String::new();
        for part in &rec.parts {
            if part.kind == IdentifierPartKind::Glue {
                pending_glue = part.text.clone();
                continue;
            }
            let text = if part.kind == IdentifierPartKind::Digits { self.digit_block_plain(&part.text) } else { part.text.clone() };
            if !out.is_empty() {
                if pending_glue == "-" && prev_kind == Some(IdentifierPartKind::Letters) && part.kind == IdentifierPartKind::Letters {
                    out.push('-');
                } else {
                    out.push(' ');
                }
            }
            out.push_str(&text);
            prev_kind = Some(part.kind);
            pending_glue.clear();
        }
        out
    }

    // -- suffixed forms ----------------------------------------------------------------------

    fn with_suffix(&self, rec: &Suffixed, _ctx: &SpanContext) -> String {
        let sfx = &rec.suffix;
        let num = &rec.value;
        if sfx.kind == SuffixKind::Decade {
            let n = self.int(num);
            let base = if num.digits.chars().count() == 4 && n.small().is_some_and(|v| (1100..=2099).contains(&v)) {
                self.words.year(&n)
            } else {
                self.words.cardinal(&n, false, true)
            };
            let mut text = format!("{base}er{}", sfx.ending);
            if !sfx.elements.is_empty() {
                text.push(' ');
                text.push_str(&sfx.elements.join("-"));
            }
            return text;
        }
        let base = self.number(num, false, &self.words.one_bound);
        if sfx.kind == SuffixKind::Percent {
            return format!("{base}{}{}", self.percent_stem, sfx.ending);
        }
        if sfx.kind == SuffixKind::Compound {
            let is_one = self.is_plain_one(num);
            let mut parts = vec![capitalize_first(&base)];
            parts.extend(sfx.elements.iter().map(|e| self.compound_element(e, is_one)));
            return parts.join("-");
        }
        if sfx.kind == SuffixKind::Word {
            let elems: Vec<String> = if sfx.elements.is_empty() { vec![sfx.chain.clone()] } else { sfx.elements.clone() };
            let first = elems[0].as_str();
            let mut text = match first.chars().next() {
                Some(ch) if is_upper_letter(ch) => {
                    let mut t = capitalize_first(&base);
                    t.push(to_lower(ch));
                    t.extend(first.chars().skip(1));
                    t
                }
                _ => base + first,
            };
            if elems.len() > 1 {
                text.push('-');
                text.push_str(&elems[1..].join("-"));
            }
            return text;
        }
        // unit not in the table, plural, identifier fallback: number and chain as written
        format!("{base} {}", sfx.chain)
    }

    // -- symbols and ranges ------------------------------------------------------------------

    /// `2½` -> `zweieinhalb`, `3¾` -> `dreidreiviertel`, `1¼` -> `eineinviertel`: the whole
    /// number in its bound form (`ein`, not `eins`) glued to the tail from
    /// `lexicon.fraction_glyph_with_whole`. A lone glyph reads `lexicon.symbols` (`ein
    /// Viertel`); a glyph without a glued tail falls back to number + glyph word.
    fn fraction_words(&self, rec: &FractionGlyph, _ctx: &SpanContext) -> String {
        let glyph = rec.glyph.to_string();
        let whole = match &rec.whole {
            // the `Verbalizer` default for a lone glyph
            None => return self.lexicon.symbol(&glyph).unwrap_or("").to_string(),
            Some(whole) => whole,
        };
        let tail = match self.lexicon.fraction_glyph_with_whole.get(&glyph) {
            None => {
                let word = self.lexicon.symbol(&glyph).unwrap_or("");
                return format!("{} {word}", self.number(whole, true, "")).trim().to_string();
            }
            Some(tail) => tail,
        };
        let whole_words = self.words.cardinal(&self.int(whole), true, false);
        self.sign(whole) + &whole_words + tail
    }

    fn range_join(&self, left: &str, right: &str, rec: &Range, _ctx: &SpanContext) -> String {
        let word = if rec.joiner == Joiner::Word {
            rec.joiner_text.as_str()
        } else if !rec.opener.is_empty() {
            self.connective("range_between")
        } else {
            self.connective("range")
        };
        format!("{left} {word} {right}")
    }
}

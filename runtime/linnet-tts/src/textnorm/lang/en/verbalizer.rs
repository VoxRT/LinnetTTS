//! `Verbalizer` for English (port of `textnorm/lang/en/verbalizer.py`): typed records -> words.
//!
//! Conventions (language specification, part C): words separated by single spaces, no hyphen
//! produced by the verbalizer itself (a hyphen in the output always comes from the input), no
//! `and` inside a cardinal; `and` joins dollars and cents. The only punctuation produced here
//! is the comma between telephone groups and the comma of `Month ordinal, year`.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::numbers::NumberWords;
use super::EnExtra;
use crate::textnorm::classes::{
    Cardinal, Case, Date, DateForm, Decimal, Digits, Identifier, IdentifierPartKind, Joiner, Measure, Money, Num,
    Ordinal, Percent, Range, Record, Sign, SuffixKind, Suffixed, Time, Year,
};
use crate::textnorm::data::{Lexicon, Patterns, TwoDigitYear};
use crate::textnorm::lang::{SpanContext, Verbalizer};
use crate::textnorm::tokens::fold;
use crate::textnorm::TextNormError;

pub struct EnglishVerbalizer {
    patterns: Arc<Patterns>,
    lexicon: Arc<Lexicon>,
    words: NumberWords,
    months: Vec<String>,
    /// `"am"`/`"pm"` -> spoken form (`A M` / `P M`); the surfaces live in `lexicon.ampm`.
    ampm_spoken: BTreeMap<String, String>,
    oclock: String,
    two_digit_year: TwoDigitYear,
    two_digit_pivot: u32,
    the: String,
    of: String,
    point: String,
    hour_words: (&'static str, &'static str),
    minute_words: (&'static str, &'static str),
    second_words: (&'static str, &'static str),
}

/// Spoken forms of a currency after the `by_marker` overlay (`forms` in the reference).
struct MoneyForms {
    major_sg: String,
    major_pl: String,
    minor_sg: String,
    minor_pl: String,
}

/// `value or ""`: a non-empty JSON string, else `None`.
fn truthy_str(value: Option<&serde_json::Value>) -> Option<&str> {
    match value {
        Some(serde_json::Value::String(s)) if !s.is_empty() => Some(s.as_str()),
        _ => None,
    }
}

/// `int(digits)` of the reference for a short digit string (saturates on anything longer).
fn int(digits: &str) -> u64 {
    let mut value: u64 = 0;
    for ch in digits.chars() {
        let d = ch.to_digit(10).unwrap_or(0) as u64;
        value = value.saturating_mul(10).saturating_add(d);
    }
    value
}

impl EnglishVerbalizer {
    pub fn new(patterns: Arc<Patterns>, lexicon: Arc<Lexicon>) -> Result<Self, TextNormError> {
        let extra: EnExtra = lexicon.extra_as()?;
        let words = NumberWords::new(&extra);
        let months = lexicon.months.clone();
        let connective = |key: &str, default: &str| -> String {
            let word = lexicon.connective(key);
            if word.is_empty() {
                default.to_string()
            } else {
                word.to_string()
            }
        };
        let the = connective("the", "the");
        let of = connective("of", "of");
        let point = connective("point", "point");
        Ok(EnglishVerbalizer {
            two_digit_year: patterns.year.two_digit_year,
            two_digit_pivot: patterns.year.two_digit_pivot,
            patterns,
            lexicon,
            words,
            months,
            ampm_spoken: extra.ampm_spoken,
            oclock: extra.oclock,
            the,
            of,
            point,
            hour_words: ("hour", "hours"),
            minute_words: ("minute", "minutes"),
            second_words: ("second", "seconds"),
        })
    }

    // -- shared number rendering -------------------------------------------------------------

    fn sign(&self, sign: Sign) -> String {
        self.sign_prefix(sign)
    }

    /// Integer part, optional `point d d`, optional scale word; no sign.
    fn unsigned(&self, num: &Num) -> String {
        let mut parts: Vec<String> = Vec::new();
        if !num.digits.is_empty() {
            parts.push(self.words.cardinal(&num.digits));
        }
        if let Some(frac) = &num.frac {
            parts.push(self.point.clone());
            parts.push(self.words.digit_by_digit(frac));
        }
        if let Some(exp) = num.scale_exp {
            parts.push(self.words.scale_word(exp));
        }
        parts.join(" ")
    }

    fn number(&self, num: &Num) -> String {
        format!("{}{}", self.sign(num.sign), self.unsigned(num))
    }

    fn is_exactly_one(num: &Num) -> bool {
        num.digits == "1" && num.frac.is_none() && num.scale_exp.is_none()
    }

    /// Digit block of an identifier: 1-3 digits -> cardinal, 4 -> pairs, 5+ -> digits.
    fn block(&self, digits: &str) -> String {
        let len = digits.chars().count();
        if len >= 5 || (len > 1 && digits.starts_with('0')) {
            return self.words.digit_by_digit(digits);
        }
        if len == 4 {
            return self.words.year(digits);
        }
        self.words.cardinal(digits)
    }

    /// Year as written in a date: two digits are expanded around the pivot.
    fn year_digits(&self, digits: &str) -> String {
        if digits.chars().count() == 2 && self.two_digit_year == TwoDigitYear::Expand {
            let century = if int(digits) <= u64::from(self.two_digit_pivot) { "20" } else { "19" };
            return self.words.year(&format!("{century}{digits}"));
        }
        self.words.year(digits)
    }

    fn money_forms(&self, rec: &Money) -> MoneyForms {
        let empty = serde_json::Value::Null;
        let forms = self.lexicon.currencies.get(&rec.currency).map(|entry| &entry.forms).unwrap_or(&empty);
        let overlay = forms.get("by_marker").and_then(|by_marker| match by_marker {
            serde_json::Value::Object(map) => map.get(&rec.marker),
            _ => None,
        });
        // `forms.update(by_marker[marker])`: a key of the overlay wins, even when it is null
        let get = |key: &str| -> Option<&serde_json::Value> {
            match overlay {
                Some(serde_json::Value::Object(map)) if map.contains_key(key) => map.get(key),
                _ => forms.get(key),
            }
        };
        let major_sg = truthy_str(get("sg")).unwrap_or("").to_string();
        let major_pl = truthy_str(get("pl")).map(str::to_string).unwrap_or_else(|| major_sg.clone());
        let minor_sg = truthy_str(get("minor_sg")).unwrap_or("").to_string();
        let minor_pl = truthy_str(get("minor_pl")).map(str::to_string).unwrap_or_else(|| minor_sg.clone());
        MoneyForms { major_sg, major_pl, minor_sg, minor_pl }
    }

    /// `5 May` reads `the fifth of May` unless `the` already stands before it.
    fn wants_article(&self, rec: &Date, ctx: &SpanContext) -> bool {
        rec.form == DateForm::DayMonth && fold(ctx.left_word(0)) != self.the
    }

    /// `05` -> `oh five`, `30` -> `thirty`, `00` -> `""`.
    fn minutes(&self, minute: &str) -> String {
        let value = int(minute);
        if value == 0 {
            return String::new();
        }
        if value < 10 {
            return format!("{} {}", self.words.oh, self.words.one(value as usize));
        }
        self.words.cardinal(minute)
    }

    fn duration(&self, rec: &Time) -> String {
        let mut parts: Vec<String> = Vec::new();
        let fields = [
            (Some(&rec.hour), self.hour_words),
            (rec.minute.as_ref(), self.minute_words),
            (rec.second.as_ref(), self.second_words),
        ];
        for (value, names) in fields {
            let value = match value {
                Some(v) => v,
                None => continue,
            };
            let count = int(value);
            if count == 0 {
                continue;
            }
            let name = if count == 1 { names.0 } else { names.1 };
            parts.push(format!("{} {}", self.words.cardinal(&count.to_string()), name));
        }
        if parts.is_empty() {
            return format!("{} {}", self.words.zero, self.second_words.1);
        }
        parts.join(" ")
    }
}

impl Verbalizer for EnglishVerbalizer {
    fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    fn patterns(&self) -> &Patterns {
        &self.patterns
    }

    // -- numbers -----------------------------------------------------------------------------

    fn cardinal(&self, rec: &Cardinal, _ctx: &SpanContext) -> String {
        if rec.value.is_one() && !rec.one_form.is_empty() {
            return rec.one_form.clone();
        }
        self.number(&rec.value)
    }

    fn ordinal(&self, rec: &Ordinal, _ctx: &SpanContext) -> String {
        let num = &rec.value;
        if num.frac.is_some() {
            return self.number(num);
        }
        format!("{}{}", self.sign(num.sign), self.words.ordinal_of(&self.unsigned(num)))
    }

    fn decimal(&self, rec: &Decimal, _ctx: &SpanContext) -> String {
        self.number(&rec.value)
    }

    fn year(&self, rec: &Year, _ctx: &SpanContext) -> String {
        format!("{}{}", self.sign(rec.value.sign), self.words.year(&rec.value.digits))
    }

    fn digits(&self, rec: &Digits, _ctx: &SpanContext) -> String {
        self.words.digit_by_digit(&rec.digits)
    }

    // -- numbers with a unit -----------------------------------------------------------------

    fn percent(&self, rec: &Percent, _ctx: &SpanContext) -> String {
        let word = self.lexicon.symbol(&rec.marker).unwrap_or("");
        format!("{} {}", self.number(&rec.value), word).trim().to_string()
    }

    fn money(&self, rec: &Money, _ctx: &SpanContext) -> String {
        let forms = self.money_forms(rec);
        let num = &rec.value;
        let sign = self.sign(num.sign);
        if rec.minor_only {
            let unit = if Self::is_exactly_one(num) { &forms.minor_sg } else { &forms.minor_pl };
            return format!("{sign}{} {unit}", self.unsigned(num)).trim().to_string();
        }
        let frac = match &num.frac {
            Some(frac) if num.scale_exp.is_none() && !forms.minor_pl.is_empty() && frac.chars().count() <= 2 => frac,
            _ => {
                let unit = if Self::is_exactly_one(num) { &forms.major_sg } else { &forms.major_pl };
                return format!("{sign}{} {unit}", self.unsigned(num)).trim().to_string();
            }
        };
        // one or two fraction digits: major unit and minor unit
        let major_digits = num.digits.trim_start_matches('0');
        let major_digits = if major_digits.is_empty() { "0" } else { major_digits };
        let major = int(major_digits);
        let minor = int(frac) * if frac.chars().count() == 1 { 10 } else { 1 };
        let mut parts: Vec<String> = Vec::new();
        if major != 0 || minor == 0 {
            let unit = if major == 1 { &forms.major_sg } else { &forms.major_pl };
            parts.push(format!("{} {unit}", self.words.cardinal(major_digits)));
        }
        if minor != 0 {
            let unit = if minor == 1 { &forms.minor_sg } else { &forms.minor_pl };
            parts.push(format!("{} {unit}", self.words.cardinal(&minor.to_string())));
        }
        let and = self.connective("and");
        let joiner = format!(" {} ", if and.is_empty() { "and" } else { and });
        format!("{sign}{}", parts.join(&joiner))
    }

    fn measure(&self, rec: &Measure, _ctx: &SpanContext) -> String {
        let (one, many) = match self.lexicon.units.get(&rec.unit) {
            Some((one, many)) => (one.as_str(), many.as_str()),
            None => (rec.unit.as_str(), rec.unit.as_str()),
        };
        let number = self.number(&rec.value);
        if rec.glue == "-" {
            return format!("{number}-{one}");
        }
        let unit = if Self::is_exactly_one(&rec.value) { one } else { many };
        format!("{number} {unit}")
    }

    // -- dates and times ---------------------------------------------------------------------

    fn date(&self, rec: &Date, ctx: &SpanContext) -> String {
        let month = if (1..=12).contains(&rec.month) {
            self.months.get(rec.month as usize - 1).map(String::as_str).unwrap_or("")
        } else {
            ""
        };
        let day = self.words.ordinal(&rec.day);
        let year = match &rec.year {
            Some(y) if !y.is_empty() => self.year_digits(y),
            _ => String::new(),
        };
        let text = match rec.form {
            DateForm::Numeric | DateForm::MonthDay => {
                return if year.is_empty() { format!("{month} {day}") } else { format!("{month} {day}, {year}") };
            }
            DateForm::DayOfMonth => format!("{day} {} {month}", self.of),
            DateForm::DayMonth => {
                // "the <ordinal> of <Month>", the article only when not already there
                let mut text = format!("{day} {} {month}", self.of);
                if self.wants_article(rec, ctx) && !ctx.range_end {
                    text = format!("{} {text}", self.the);
                }
                text
            }
        };
        if year.is_empty() {
            text
        } else {
            format!("{text} {year}")
        }
    }

    fn time(&self, rec: &Time, _ctx: &SpanContext) -> String {
        if rec.duration {
            return self.duration(rec);
        }
        let hour_value = int(&rec.hour);
        let hour = self.words.cardinal(&hour_value.to_string());
        if let Some(ampm) = rec.ampm {
            let marker = self.ampm_spoken.get(ampm.as_str()).map(String::as_str).unwrap_or("");
            let minutes = match &rec.minute {
                Some(minute) => self.minutes(minute),
                None => String::new(),
            };
            return [hour.as_str(), minutes.as_str(), marker]
                .iter()
                .filter(|p| !p.is_empty())
                .copied()
                .collect::<Vec<_>>()
                .join(" ");
        }
        let minute = match &rec.minute {
            Some(minute) => minute,
            None => return hour,
        };
        let military = hour_value >= 13 || (rec.hour.chars().count() == 2 && rec.hour.starts_with('0'));
        let minutes = self.minutes(minute);
        if minutes.is_empty() {
            if military {
                return format!("{hour} {}", self.words.hundred);
            }
            return format!("{hour} {}", self.oclock);
        }
        format!("{hour} {minutes}")
    }

    // -- codes (telephone and version use the `Verbalizer` defaults) ------------------------

    fn identifier(&self, rec: &Identifier, _ctx: &SpanContext) -> String {
        let mut out = String::new();
        for part in &rec.parts {
            if part.kind == IdentifierPartKind::Glue {
                out.push_str(&part.text);
                continue;
            }
            let text =
                if part.kind == IdentifierPartKind::Letters { part.text.clone() } else { self.block(&part.text) };
            if !out.is_empty() && !matches!(out.chars().last(), Some(' ') | Some('-')) {
                out.push(' ');
            }
            out.push_str(&text);
        }
        out
    }

    fn with_suffix(&self, rec: &Suffixed, ctx: &SpanContext) -> String {
        let suffix = &rec.suffix;
        let num = &rec.value;
        match suffix.kind {
            SuffixKind::Decade => {
                let base = if num.digits.chars().count() == 4 {
                    self.words.year(&num.digits)
                } else {
                    self.words.cardinal(&num.digits)
                };
                format!("{}{}", self.sign(num.sign), self.words.plural_of(&base))
            }
            SuffixKind::Plural => format!("{}{}", self.sign(num.sign), self.words.plural_of(&self.unsigned(num))),
            SuffixKind::Ordinal => format!("{}{}", self.sign(num.sign), self.words.ordinal_of(&self.unsigned(num))),
            SuffixKind::Percent => {
                let percent = self.lexicon.symbol("%").unwrap_or("percent");
                format!("{} {percent} {}", self.number(num), suffix.chain)
            }
            SuffixKind::Unit => {
                let unit = if suffix.unit.is_empty() { &suffix.chain } else { &suffix.unit };
                let glue = if suffix.glue.is_empty() { " " } else { suffix.glue.as_str() };
                let measure =
                    Measure { value: num.clone(), unit: unit.clone(), glue: glue.to_string(), case: Case::None };
                self.measure(&measure, ctx)
            }
            SuffixKind::Scale => {
                let exp = suffix.scale_exp.unwrap_or(0);
                let mut scaled = num.clone();
                scaled.scale_exp = Some(exp);
                scaled.scale_text = suffix.chain.clone();
                self.number(&scaled)
            }
            SuffixKind::Compound => format!("{}-{}", self.number(num), suffix.chain),
            SuffixKind::Identifier => {
                let head = if num.frac.is_none() && num.sign == Sign::None {
                    self.block(&num.digits)
                } else {
                    self.number(num)
                };
                format!("{head} {}", suffix.chain)
            }
            SuffixKind::Word if suffix.chain == "x" => {
                let times = self.lexicon.symbol("x_after_number").unwrap_or("times");
                format!("{} {times}", self.number(num))
            }
            SuffixKind::Word | SuffixKind::None => format!("{} {}", self.number(num), suffix.chain),
        }
    }

    // -- ranges ------------------------------------------------------------------------------

    fn range_join(&self, left: &str, right: &str, rec: &Range, ctx: &SpanContext) -> String {
        let joiner: &str = if rec.joiner == Joiner::Word {
            &rec.joiner_text
        } else if !rec.opener.is_empty() {
            let word = self.connective("range_between");
            if word.is_empty() {
                "and"
            } else {
                word
            }
        } else {
            let word = self.connective("range");
            if word.is_empty() {
                "to"
            } else {
                word
            }
        };
        let mut text = format!("{left} {joiner} {right}");
        // `3rd-5th May`: the article of the date goes once, before the whole range
        if let Record::Date(date) = rec.right.as_ref() {
            if self.wants_article(date, ctx) {
                text = format!("{} {text}", self.the);
            }
        }
        text
    }
}

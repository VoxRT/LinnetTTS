//! German `LangHooks` (port of `textnorm/lang/de/hooks.py`): the context decisions the scanner
//! delegates to the language.
//!
//! All word lists come from `lexicon.json` (`sentence_starters`, `case_en`,
//! `case_en_prep_der`, `case_e`, `case_es`, `unit_dat_left`, `year_left`, `year_right`,
//! `abbrev_guard`, `months`, `month_abbr`, `units`, `scales`, `coordinators`, `percent_stem`,
//! `decade_suffixes`). Matching is exact (case-sensitive) unless stated otherwise.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use super::DeExtra;
use crate::textnorm::classes::{
    Case, Cls, DotDecision, Guard, Suffix, SuffixKind, CLOSING_PUNCT, OPENING_PUNCT,
};
use crate::textnorm::data::{Lexicon, Patterns};
use crate::textnorm::lang::{DotContext, LangHooks};
use crate::textnorm::tokens::{fold, is_latin_letter, is_lower, is_upper_letter};
use crate::textnorm::TextNormError;

/// First word of `text` after transparent quotes/brackets: `(letters, letters_with_dot)`. The
/// second form carries an attached trailing `.` when present (`"Okt."`).
pub fn first_word(text: &str) -> (String, String) {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n && (chars[i] == ' ' || OPENING_PUNCT.contains(&chars[i]) || CLOSING_PUNCT.contains(&chars[i])) {
        i += 1;
    }
    let mut j = i;
    while j < n && is_latin_letter(chars[j]) {
        j += 1;
    }
    let word: String = chars[i..j].iter().collect();
    if !word.is_empty() && j < n && chars[j] == '.' {
        let dotted = format!("{word}.");
        return (word, dotted);
    }
    (word.clone(), word)
}

/// The word starts with an upper-case letter (`_capital` in the reference).
fn capital(word: &str) -> bool {
    match word.chars().next() {
        Some(ch) => is_upper_letter(ch),
        None => false,
    }
}

fn set_of(words: &[String]) -> HashSet<String> {
    words.iter().cloned().collect()
}

pub struct GermanHooks {
    #[allow(dead_code)]
    patterns: Arc<Patterns>,
    #[allow(dead_code)]
    lexicon: Arc<Lexicon>,
    percent_stem: String,
    decade_suffixes: HashSet<String>,
    coordinators: HashSet<String>,
    starters: HashSet<String>,
    months: HashSet<String>,
    /// Abbreviation surfaces with and without their dot.
    month_abbr: HashSet<String>,
    weekdays: HashSet<String>,
    case_en: HashSet<String>,
    case_en_prep_der: HashSet<String>,
    case_e: HashSet<String>,
    case_es: HashSet<String>,
    case_words: HashSet<String>,
    unit_dat_left: HashSet<String>,
    /// Folded.
    year_left: HashSet<String>,
    year_right: Vec<String>,
    abbrevs: HashSet<String>,
    units: HashSet<String>,
    /// Scale surface -> exponent.
    scales: BTreeMap<String, i32>,
    currency_surfaces: HashSet<String>,
    dotted_keep: HashSet<String>,
    one_bound: String,
    one: String,
}

impl GermanHooks {
    pub fn new(patterns: Arc<Patterns>, lexicon: Arc<Lexicon>) -> Result<Self, TextNormError> {
        let extra: DeExtra = lexicon.extra_as()?;
        let mut month_abbr: HashSet<String> = lexicon.month_abbr.keys().cloned().collect();
        for key in lexicon.month_abbr.keys() {
            month_abbr.insert(key.trim_end_matches('.').to_string());
        }
        let mut weekdays = set_of(&lexicon.weekdays);
        weekdays.extend(lexicon.weekday_abbr.iter().cloned());
        let case_en = set_of(&extra.case_en);
        let case_en_prep_der = set_of(&extra.case_en_prep_der);
        let case_e = set_of(&extra.case_e);
        let case_es = set_of(&extra.case_es);
        let mut case_words = case_en.clone();
        case_words.extend(case_en_prep_der.iter().cloned());
        case_words.extend(case_e.iter().cloned());
        case_words.extend(case_es.iter().cloned());
        let units: HashSet<String> = lexicon.units.keys().cloned().collect();
        let scales: BTreeMap<String, i32> = lexicon.scales.iter().map(|(k, v)| (k.clone(), v.exp)).collect();
        let mut currency_surfaces: HashSet<String> = HashSet::new();
        for entry in lexicon.currencies.values() {
            currency_surfaces.extend(entry.symbols.iter().cloned());
            currency_surfaces.extend(entry.words.iter().cloned());
        }
        let dotted_keep: HashSet<String> = lexicon
            .month_abbr
            .keys()
            .chain(lexicon.units.keys())
            .chain(lexicon.scales.keys())
            .filter(|k| k.ends_with('.'))
            .cloned()
            .collect();
        let one = extra.ones.get(1).cloned().unwrap_or_default();
        Ok(GermanHooks {
            percent_stem: extra.percent_stem.clone(),
            decade_suffixes: set_of(&extra.decade_suffixes),
            coordinators: set_of(&lexicon.coordinators),
            starters: set_of(&lexicon.sentence_starters),
            months: set_of(&lexicon.months),
            month_abbr,
            weekdays,
            case_en,
            case_en_prep_der,
            case_e,
            case_es,
            case_words,
            unit_dat_left: set_of(&extra.unit_dat_left),
            year_left: extra_folded(&lexicon.year_left),
            year_right: lexicon.year_right.clone(),
            abbrevs: set_of(&lexicon.abbrev_guard),
            units,
            scales,
            currency_surfaces,
            dotted_keep,
            one_bound: extra.one_bound.clone(),
            one,
            patterns,
            lexicon,
        })
    }

    // -- dots ---------------------------------------------------------------------------------

    fn closes_sentence(&self, right: &str) -> bool {
        let chars: Vec<char> = right.chars().collect();
        let mut i = 0;
        while i < chars.len() && CLOSING_PUNCT.contains(&chars[i]) {
            i += 1;
        }
        if i == 0 {
            return false;
        }
        let rest: String = chars[i..].iter().collect();
        let rest = rest.trim_start_matches(' ');
        rest.is_empty() || self.sentence_start(rest)
    }
}

fn extra_folded(words: &[String]) -> HashSet<String> {
    words.iter().map(|w| fold(w)).collect()
}

impl LangHooks for GermanHooks {
    fn dot_after_number(&self, left: &[String], right: &str, ctx: &DotContext) -> DotDecision {
        let (word, dotted) = first_word(right);
        // 1. a month name or abbreviation follows: the dot is the day marker
        if !word.is_empty()
            && (self.months.contains(&word) || self.month_abbr.contains(&dotted) || self.month_abbr.contains(&word))
        {
            return DotDecision::Ordinal;
        }
        let w0 = left.first().map(String::as_str).unwrap_or("");
        let w1 = left.get(1).map(String::as_str).unwrap_or("");
        let at_end = right.is_empty() || self.closes_sentence(right);
        // `bis` is both a case word (before an ordinal day) and the end of a count
        // (`bis 3.`): before a sentence end the number is a cardinal
        if fold(w0) == "bis" && (at_end || self.sentence_start(right)) {
            return DotDecision::SentenceEnd;
        }
        // 2. an article, pronoun or preposition before the number makes it an ordinal
        if self.case_en.contains(w0) || self.case_e.contains(w0) || self.case_es.contains(w0) {
            return DotDecision::Ordinal;
        }
        if w0 == "der" && self.case_en_prep_der.contains(w1) {
            return DotDecision::Ordinal;
        }
        // 3. list item at the start of a line
        if ctx.line_start && ctx.n_enum_lines >= ctx.enumerator_min_lines {
            return DotDecision::Enumerator;
        }
        // 4. end of the input or of the sentence
        if at_end || self.sentence_start(right) {
            return DotDecision::SentenceEnd;
        }
        // 5. default: ordinal
        DotDecision::Ordinal
    }

    fn sentence_start(&self, right: &str) -> bool {
        let (word, _) = first_word(right);
        !word.is_empty() && self.starters.contains(&word)
    }

    // -- years --------------------------------------------------------------------------------

    fn year_context(&self, left: &[String], right: &str) -> bool {
        if let Some(w0) = left.first() {
            if self.year_left.contains(&fold(w0)) {
                return true;
            }
            if self.months.contains(w0) || self.month_abbr.contains(w0) {
                return true;
            }
            if left.len() > 1 && self.year_left.contains(&fold(&format!("{} {w0}", left[1]))) {
                return true;
            }
        }
        for marker in &self.year_right {
            if right.starts_with(marker.as_str()) {
                return true;
            }
        }
        false
    }

    // -- suffixes -----------------------------------------------------------------------------

    fn attached_suffix(&self, _number: &str, glue: &str, chain: &str) -> Suffix {
        let elements: Vec<String> = chain.split('-').map(str::to_string).collect();
        let first = elements[0].as_str();
        let last = elements[elements.len() - 1].as_str();
        if glue == "%" {
            if let Some(ending) = first.strip_prefix("ig") {
                if elements.len() == 1 {
                    let mut s = Suffix::new(SuffixKind::Percent, glue, chain);
                    s.ending = ending.to_string();
                    return s;
                }
            }
            return Suffix::none();
        }
        if glue == "-" {
            if let Some(ending) = first.strip_prefix(self.percent_stem.as_str()) {
                if elements.len() == 1 {
                    let mut s = Suffix::new(SuffixKind::Percent, glue, chain);
                    s.ending = ending.to_string();
                    return s;
                }
            }
            if elements.len() == 1 {
                if self.units.contains(first) {
                    let mut s = Suffix::new(SuffixKind::Unit, glue, chain);
                    s.unit = first.to_string();
                    return s;
                }
                if self.currency_surfaces.contains(first) {
                    let mut s = Suffix::new(SuffixKind::Compound, glue, chain);
                    s.elements = elements.clone();
                    return s;
                }
                let mut s = Suffix::new(SuffixKind::Word, glue, chain);
                s.elements = elements.clone();
                return s;
            }
            if capital(last) {
                let mut s = Suffix::new(SuffixKind::Compound, glue, chain);
                s.elements = elements.clone();
                return s;
            }
            let mut s = Suffix::new(SuffixKind::Word, glue, chain);
            s.elements = elements.clone();
            return s;
        }
        // glue "": letters directly after the digits
        if chain.starts_with('\'') {
            // `1990's` is an English form; German does not use it
            return Suffix::none();
        }
        if self.decade_suffixes.contains(first) {
            let mut s = Suffix::new(SuffixKind::Decade, glue, chain);
            s.ending = first.chars().skip(2).collect();
            s.elements = elements[1..].to_vec();
            return s;
        }
        if self.units.contains(first) && elements.len() == 1 {
            let mut s = Suffix::new(SuffixKind::Unit, glue, chain);
            s.unit = first.to_string();
            return s;
        }
        if let Some(exp) = self.scales.get(first) {
            if elements.len() == 1 {
                let mut s = Suffix::new(SuffixKind::Scale, glue, chain);
                s.scale_exp = Some(*exp);
                return s;
            }
        }
        if elements.len() >= 2 && capital(last) && (self.units.contains(first) || self.currency_surfaces.contains(first)) {
            let mut s = Suffix::new(SuffixKind::Compound, glue, chain);
            s.elements = elements.clone();
            return s;
        }
        if elements.len() == 1 && is_lower(first) && first.chars().count() >= 3 {
            let mut s = Suffix::new(SuffixKind::Word, glue, chain);
            s.elements = elements.clone();
            return s;
        }
        Suffix::new(SuffixKind::Identifier, glue, chain)
    }

    // -- case ---------------------------------------------------------------------------------

    /// Ordinals, dates and money: dative after `am`/`im`/`dem`..., nominative after
    /// `der`/`die`/`das`, `-es` after `ein`/`kein`.... A measure (`vor 1 Jahr`) takes the dative
    /// only after a preposition from `unit_dat_left`.
    fn case_hint(&self, left: &[String], cls: Cls) -> Case {
        if cls == Cls::Measure {
            return match left.first() {
                Some(w0) if self.unit_dat_left.contains(w0) => Case::Dat,
                _ => Case::None,
            };
        }
        let w0 = left.first().map(String::as_str).unwrap_or("");
        let w1 = left.get(1).map(String::as_str).unwrap_or("");
        if w0.is_empty() {
            return Case::None;
        }
        // a coordinated second number (`am 15. und 16. Mai`) takes the case of the first
        if self.coordinators.contains(w0) {
            return self.case_hint(&left[1..], cls);
        }
        if self.case_en.contains(w0) {
            return Case::Dat;
        }
        if w0 == "der" {
            if self.case_en_prep_der.contains(w1) {
                return Case::Dat;
            }
            // a noun before `der` (`Spieler der 3. Liga`, `Ende der 2. Runde`): genitive or
            // dative feminine, ending `-en`; a weekday or a sentence starter keeps the nominative
            if capital(w1)
                && !self.starters.contains(w1)
                && !self.case_words.contains(w1)
                && !self.weekdays.contains(w1)
                && !w1.ends_with('.')
            {
                return Case::Dat;
            }
        }
        if self.case_e.contains(w0) {
            return Case::Nom;
        }
        if self.case_es.contains(w0) {
            return Case::Ein;
        }
        Case::None
    }

    // -- one ----------------------------------------------------------------------------------

    fn one_form(&self, right: &str) -> String {
        let (word, _) = first_word(right);
        if capital(&word) && !self.starters.contains(&word) {
            return self.one_bound.clone();
        }
        self.one.clone()
    }

    // -- abbreviations ------------------------------------------------------------------------

    fn abbrev_guard(&self, token: &str, left: &[String], _right: &str) -> Guard {
        if self.abbrevs.contains(token) || self.dotted_keep.contains(token) {
            return Guard::KeepDot;
        }
        if let Some(w0) = left.first() {
            if self.abbrevs.contains(&format!("{w0} {token}")) || self.abbrevs.contains(&format!("{w0}{token}")) {
                return Guard::KeepDot;
            }
        }
        Guard::SentenceEnd
    }
}

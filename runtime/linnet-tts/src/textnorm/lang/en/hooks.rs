//! `LangHooks` for English (port of `textnorm/lang/en/hooks.py`): the context decisions the
//! scanner delegates to the language.

use std::collections::HashSet;
use std::sync::Arc;

use super::numbers::{NBSP, TRAILING_PUNCT};
use super::EnExtra;
use crate::textnorm::classes::{DotDecision, Guard, Suffix, SuffixKind};
use crate::textnorm::data::{Lexicon, Patterns};
use crate::textnorm::lang::{DotContext, LangHooks};
use crate::textnorm::tokens::{fold, is_ascii_digit, is_latin_letter, is_upper, is_upper_letter};
use crate::textnorm::TextNormError;

/// First characters of `right` that open a new sentence besides a capital letter.
pub const SENTENCE_OPENERS: &[char] = &['"', '\u{201C}', '\u{2018}', '\'', '(', '['];

pub struct EnglishHooks {
    lexicon: Arc<Lexicon>,
    ordinal_suffixes: HashSet<String>,
    units_spaced_only: HashSet<String>,
    stoplist: HashSet<String>,
    one_word: String,
    year_left: HashSet<String>,
    year_right: HashSet<String>,
    abbrev: HashSet<String>,
    abbrev_fold: HashSet<String>,
    abbrev_before_digit: HashSet<String>,
    abbrev_before_digit_fold: HashSet<String>,
}

impl EnglishHooks {
    pub fn new(patterns: Arc<Patterns>, lexicon: Arc<Lexicon>) -> Result<Self, TextNormError> {
        let extra: EnExtra = lexicon.extra_as()?;
        let one_word = extra
            .ones
            .get(1)
            .cloned()
            .ok_or_else(|| TextNormError::Data("lexicon.json (en): ones needs at least two entries".to_string()))?;

        let ordinal_suffixes = patterns.ordinal.suffixes.iter().map(|s| fold(s)).collect();
        let units_spaced_only = lexicon.units_spaced_only.iter().cloned().collect();
        let stoplist = lexicon.identifier_stoplist.iter().cloned().collect();

        let mut year_left: HashSet<String> = lexicon.year_left.iter().map(|w| fold(w)).collect();
        // a month name to the left makes a four-digit number a year (`March 3, 1066`)
        for month in &lexicon.months {
            year_left.insert(fold(month));
        }
        for abbr in lexicon.month_abbr.keys() {
            let stem = fold(abbr).trim_end_matches('.').to_string();
            year_left.insert(format!("{stem}."));
            year_left.insert(stem);
        }
        let year_right = lexicon.year_right.iter().map(|w| w.trim_end_matches('.').to_string()).collect();

        let abbrev: HashSet<String> = lexicon.abbrev_guard.iter().cloned().collect();
        let abbrev_fold = abbrev.iter().map(|w| fold(w)).collect();
        let abbrev_before_digit: HashSet<String> = lexicon.abbrev_guard_before_digit.iter().cloned().collect();
        let abbrev_before_digit_fold = abbrev_before_digit.iter().map(|w| fold(w)).collect();

        Ok(EnglishHooks {
            lexicon,
            ordinal_suffixes,
            units_spaced_only,
            stoplist,
            one_word,
            year_left,
            year_right,
            abbrev,
            abbrev_fold,
            abbrev_before_digit,
            abbrev_before_digit_fold,
        })
    }
}

impl LangHooks for EnglishHooks {
    // -- dots ---------------------------------------------------------------------------------

    /// A dot after a number is never an ordinal marker in English. At the start of an input
    /// line, followed by a word, it is a list enumerator; otherwise it ends the sentence.
    fn dot_after_number(&self, _left: &[String], right: &str, ctx: &DotContext) -> DotDecision {
        if ctx.line_start && ctx.n_enum_lines >= ctx.enumerator_min_lines {
            if let Some(first) = right.chars().next() {
                if is_latin_letter(first) {
                    return DotDecision::Enumerator;
                }
            }
        }
        DotDecision::SentenceEnd
    }

    /// `right` begins a sentence when its first character is a capital letter, an opening
    /// quote or an opening bracket.
    fn sentence_start(&self, right: &str) -> bool {
        let text = right.trim_start_matches(' ');
        let first = match text.chars().next() {
            Some(ch) => ch,
            None => return false,
        };
        if SENTENCE_OPENERS.contains(&first) {
            return true;
        }
        is_upper_letter(first)
    }

    // -- years --------------------------------------------------------------------------------

    fn year_context(&self, left: &[String], right: &str) -> bool {
        if let Some(nearest) = left.first() {
            let word = fold(nearest);
            if self.year_left.contains(&word) || self.year_left.contains(word.trim_end_matches('.')) {
                return true;
            }
        }
        let mut first = right.trim_start_matches(' ');
        if let Some(end) = first.find(' ') {
            first = &first[..end];
        }
        let first = first.trim_end_matches(TRAILING_PUNCT);
        !first.is_empty() && self.year_right.contains(first)
    }

    // -- letters glued to a number -----------------------------------------------------------

    fn attached_suffix(&self, number: &str, glue: &str, chain: &str) -> Suffix {
        if glue == "%" {
            return Suffix::none();
        }
        let elements: Vec<String> = chain.split('-').map(str::to_string).collect();
        let head = elements[0].as_str();
        if glue == "-" {
            if elements.len() == 1 && self.lexicon.units.contains_key(head) {
                let mut suffix = Suffix::new(SuffixKind::Unit, glue, chain);
                suffix.unit = head.to_string();
                return suffix;
            }
            let mut suffix = Suffix::new(SuffixKind::Compound, glue, chain);
            suffix.elements = elements;
            return suffix;
        }
        // glue "": letters directly after the digits
        let plain: String = number.chars().filter(|&ch| ch != ',' && ch != NBSP).collect();
        let apostrophe = plain.starts_with('\'');
        // `1990s`, `1990's`, `'90s`: the plural of the number words (E6)
        let folded_chain = fold(chain);
        if (folded_chain == "s" || folded_chain == "'s") && !plain.contains('.') {
            let digits = plain.trim_start_matches('\'');
            let kind = if apostrophe || digits.chars().count() == 4 { SuffixKind::Decade } else { SuffixKind::Plural };
            return Suffix::new(kind, glue, chain);
        }
        if apostrophe || chain.starts_with('\'') {
            return Suffix::none();
        }
        if self.ordinal_suffixes.contains(&folded_chain) {
            return Suffix::new(SuffixKind::Ordinal, glue, chain);
        }
        if elements.len() == 1 && self.lexicon.units.contains_key(head) && !self.units_spaced_only.contains(head) {
            let mut suffix = Suffix::new(SuffixKind::Unit, glue, chain);
            suffix.unit = head.to_string();
            return suffix;
        }
        if chain == "x" {
            let mut suffix = Suffix::new(SuffixKind::Word, glue, chain);
            suffix.elements = elements;
            return suffix;
        }
        if is_upper(head) && !self.stoplist.contains(head) {
            let mut suffix = Suffix::new(SuffixKind::Identifier, glue, chain);
            suffix.elements = elements;
            return suffix;
        }
        let mut suffix = Suffix::new(SuffixKind::Word, glue, chain);
        suffix.elements = elements;
        suffix
    }

    // -- grammar ------------------------------------------------------------------------------

    // `case_hint`: English has no grammatical case; the trait default (`Case::None`) is the
    // reference body.

    fn one_form(&self, _right: &str) -> String {
        self.one_word.clone()
    }

    /// `Mr.`, `fig.`, `e.g.` (two-word forms arrive as `left[0] + token`) keep their dot;
    /// `No.`, `p.`, `c.`, `sec.` keep it only before a digit.
    fn abbrev_guard(&self, token: &str, left: &[String], right: &str) -> Guard {
        let mut candidates: Vec<String> = vec![token.to_string()];
        if let Some(nearest) = left.first() {
            if nearest.ends_with('.') {
                candidates.push(format!("{nearest}{token}"));
            }
        }
        for cand in &candidates {
            if self.abbrev.contains(cand) || self.abbrev_fold.contains(&fold(cand)) {
                return Guard::KeepDot;
            }
        }
        let first = right.trim_start_matches(' ').chars().next();
        let before_digit = matches!(first, Some(ch) if is_ascii_digit(ch));
        if before_digit {
            for cand in &candidates {
                if self.abbrev_before_digit.contains(cand) || self.abbrev_before_digit_fold.contains(&fold(cand)) {
                    return Guard::KeepDot;
                }
            }
        }
        Guard::SentenceEnd
    }
}

//! Language module `en` (port of `textnorm/lang/en/`): tables in `data/en`, [`EnglishVerbalizer`]
//! and [`EnglishHooks`].
//!
//! Reading conventions (language specification, part C): US-style cardinals without `and`
//! (`one hundred twenty three`), years in pairs (`nineteen ninety nine`, `two thousand five`),
//! `and` between dollars and cents, 12-hour times with `A M` / `P M`, 24-hour times with
//! `hundred`, telephone numbers digit by digit with a comma between groups, letter blocks passed
//! through as written.
//!
//! One Rust function per Python function: `numbers.rs` <- `numbers.py`, `hooks.rs` <-
//! `hooks.py`, `verbalizer.rs` <- `verbalizer.py`. Methods the Python classes do not override
//! keep the trait defaults of `lang/mod.rs`.

pub mod hooks;
pub mod numbers;
pub mod verbalizer;

use std::collections::BTreeMap;

use serde::Deserialize;

pub use hooks::EnglishHooks;
pub use numbers::NumberWords;
pub use verbalizer::EnglishVerbalizer;

use super::{build_module, LanguageModule};
use crate::textnorm::TextNormError;

fn default_digit_zero() -> String {
    "zero".to_string()
}
fn default_digit_oh() -> String {
    "oh".to_string()
}
fn default_oclock() -> String {
    "o'clock".to_string()
}

/// Language-free keys of `data/en/lexicon.json` (the ones `lang/en/*.py` index directly).
/// Defaults follow the `.get(key, default)` fallbacks of the reference.
#[derive(Debug, Clone, Deserialize)]
pub struct EnExtra {
    /// zero .. nineteen
    pub ones: Vec<String>,
    /// `"2"` -> twenty .. `"9"` -> ninety
    pub tens: BTreeMap<String, String>,
    /// `""`, thousand, million, ...
    pub scale_words: Vec<String>,
    pub hundred: String,
    pub ordinal_irregular: BTreeMap<String, String>,
    #[serde(default = "default_digit_zero")]
    pub digit_zero: String,
    #[serde(default = "default_digit_oh")]
    pub digit_oh: String,
    #[serde(default = "default_oclock")]
    pub oclock: String,
    /// `"am"`/`"pm"` -> spoken form (`A M` / `P M`).
    #[serde(default)]
    pub ampm_spoken: BTreeMap<String, String>,
}

/// Build the English language module.
pub fn build() -> Result<LanguageModule, TextNormError> {
    build_module("en", EnglishHooks::new, EnglishVerbalizer::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textnorm::classes::{Guard, Suffix, SuffixKind};

    #[test]
    fn module_builds() {
        let module = build().expect("en module");
        assert_eq!(module.code, "en");
    }

    #[test]
    fn hooks_follow_the_reference() {
        let module = build().expect("en module");
        let hooks = module.hooks.as_ref();
        assert!(hooks.sentence_start(" He left"));
        assert!(hooks.sentence_start("\"Quoted"));
        assert!(!hooks.sentence_start("he left"));
        assert!(!hooks.sentence_start(""));
        assert!(hooks.year_context(&["in".to_string()], ""));
        assert!(hooks.year_context(&["Sept.".to_string()], ""));
        assert!(!hooks.year_context(&["about".to_string()], "apples"));
        assert_eq!(hooks.attached_suffix("1990", "", "s").kind, SuffixKind::Decade);
        assert_eq!(hooks.attached_suffix("'90", "", "s").kind, SuffixKind::Decade);
        assert_eq!(hooks.attached_suffix("30", "", "s").kind, SuffixKind::Plural);
        assert_eq!(hooks.attached_suffix("1", "", "st").kind, SuffixKind::Ordinal);
        assert_eq!(hooks.attached_suffix("5", "", "km").kind, SuffixKind::Unit);
        assert_eq!(hooks.attached_suffix("5", "-", "km").kind, SuffixKind::Unit);
        assert_eq!(hooks.attached_suffix("5", "-", "year-old").kind, SuffixKind::Compound);
        assert_eq!(hooks.attached_suffix("4", "", "x").kind, SuffixKind::Word);
        assert_eq!(hooks.attached_suffix("4", "", "K").kind, SuffixKind::Identifier);
        assert_eq!(hooks.attached_suffix("5", "", "AM").kind, SuffixKind::Word);
        assert_eq!(hooks.attached_suffix("5", "%", "ige"), Suffix::none());
        assert_eq!(hooks.one_form("apples"), "one");
        assert_eq!(hooks.abbrev_guard("Mr.", &[], "Smith"), Guard::KeepDot);
        assert_eq!(hooks.abbrev_guard("No.", &[], "5"), Guard::KeepDot);
        assert_eq!(hooks.abbrev_guard("No.", &[], "Way"), Guard::SentenceEnd);
        assert_eq!(hooks.abbrev_guard("g.", &["e.".to_string()], "the"), Guard::KeepDot);
    }
}

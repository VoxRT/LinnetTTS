//! Language module `de` (port of `textnorm/lang/de/`): tables in `data/de`, `GermanVerbalizer`
//! and `GermanHooks`.
//!
//! * [`numbers`] - cardinal / ordinal-stem / year spelling from the lexicon tables;
//! * [`hooks`] - `GermanHooks` (dot after a number, sentence starts, year context, attached
//!   suffixes, grammatical case, the form of 1, abbreviation dots);
//! * [`verbalizer`] - `GermanVerbalizer` (one method per record class).
//!
//! The language-free lexicon keys are read once into [`DeExtra`] with
//! `Lexicon::extra_as::<DeExtra>()`; both the hooks and the verbalizer build their tables from
//! it (the reference reads the same keys straight from the lexicon dictionary).

pub mod hooks;
pub mod numbers;
pub mod verbalizer;

use std::collections::BTreeMap;

use serde::Deserialize;

use super::{build_module, LanguageModule};
use crate::textnorm::TextNormError;

pub use hooks::GermanHooks;
pub use verbalizer::GermanVerbalizer;

/// One entry of `lexicon["scale_words"]`: `{exp, one, many}`.
#[derive(Debug, Clone, Deserialize)]
pub struct ScaleWord {
    pub exp: i32,
    pub one: String,
    pub many: String,
}

/// Language-free keys of `data/de/lexicon.json` read by this module (`schema.md`, German
/// section). Keys the reference indexes directly are required here too.
#[derive(Debug, Clone, Deserialize)]
pub struct DeExtra {
    pub ones: Vec<String>,
    pub one_bound: String,
    pub tens: BTreeMap<String, String>,
    pub hundred: String,
    pub thousand: String,
    pub and: String,
    pub scale_words: Vec<ScaleWord>,
    pub ordinal_stems: BTreeMap<String, String>,
    pub ordinal_suffix_lt20: String,
    pub ordinal_suffix_ge20: String,
    pub ordinal_default_ending: String,
    pub ordinal_date_default_ending: String,
    pub one_dat: BTreeMap<String, String>,
    pub unit_dat_left: Vec<String>,
    pub case_en: Vec<String>,
    pub case_en_prep_der: Vec<String>,
    pub case_e: Vec<String>,
    pub case_es: Vec<String>,
    pub percent_stem: String,
    pub decade_suffixes: Vec<String>,
}

/// Build the German language module.
pub fn build() -> Result<LanguageModule, TextNormError> {
    build_module("de", GermanHooks::new, GermanVerbalizer::new)
}

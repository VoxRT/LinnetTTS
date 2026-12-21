//! Language module `de` (port of `textnorm/lang/de/`): tables in `data/de`, `GermanVerbalizer`
//! and `GermanHooks`.
//!
//! STUB: the language is registered but not ported yet; [`build`] reports
//! [`TextNormError::NotImplemented`]. The port adds `numbers.rs`, `hooks.rs` and
//! `verbalizer.rs` next to this file (one Rust function per Python function of
//! `lang/de/numbers.py`, `lang/de/hooks.py`, `lang/de/verbalizer.py`) and replaces the body
//! of [`build`] with
//!
//! ```ignore
//! build_module("de", |p, l| GermanHooks::new(p, l), |p, l| GermanVerbalizer::new(p, l))
//! ```
//!
//! The language-free lexicon keys (`ones`, `one_bound`, `tens`, `hundred`, `thousand`, `and`,
//! `scale_words`, `ordinal_stems`, `ordinal_suffix_lt20`, `ordinal_suffix_ge20`,
//! `ordinal_default_ending`, `ordinal_date_default_ending`, `letters_spoken`, `one_dat`,
//! `unit_dat_left`, `case_en`, `case_en_prep_der`, `case_e`, `case_es`, `percent_stem`,
//! `decade_suffixes`) are read with `Lexicon::extra_as::<DeExtra>()` where `DeExtra` is a
//! `#[derive(Deserialize)]` struct of the module.

use super::LanguageModule;
use crate::textnorm::TextNormError;

/// Build the German language module. Not implemented yet.
pub fn build() -> Result<LanguageModule, TextNormError> {
    Err(TextNormError::NotImplemented("de"))
}

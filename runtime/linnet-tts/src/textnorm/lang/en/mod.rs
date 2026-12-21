//! Language module `en` (port of `textnorm/lang/en/`): tables in `data/en`, `EnglishVerbalizer`
//! and `EnglishHooks`.
//!
//! STUB: the language is registered but not ported yet; [`build`] reports
//! [`TextNormError::NotImplemented`]. The port adds `numbers.rs`, `hooks.rs` and
//! `verbalizer.rs` next to this file (one Rust function per Python function of
//! `lang/en/numbers.py`, `lang/en/hooks.py`, `lang/en/verbalizer.py`) and replaces the body
//! of [`build`] with
//!
//! ```ignore
//! build_module("en", |p, l| EnglishHooks::new(p, l), |p, l| EnglishVerbalizer::new(p, l))
//! ```
//!
//! The language-free lexicon keys (`ones`, `tens`, `scale_words`, `hundred`,
//! `ordinal_irregular`, `digit_oh`, `digit_zero`, `oclock`, `ampm_spoken`) are read with
//! `Lexicon::extra_as::<EnExtra>()` where `EnExtra` is a `#[derive(Deserialize)]` struct of
//! the module.

use super::LanguageModule;
use crate::textnorm::TextNormError;

/// Build the English language module. Not implemented yet.
pub fn build() -> Result<LanguageModule, TextNormError> {
    Err(TextNormError::NotImplemented("en"))
}

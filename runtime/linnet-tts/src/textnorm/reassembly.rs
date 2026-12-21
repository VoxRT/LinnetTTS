//! Stage 4: reassembly (port of `textnorm/reassembly.py`). Splices the verbalized spans back
//! into the sanitized text.
//!
//! Core rules (identical for every language):
//!
//! * text outside spans is copied as written (punctuation and case preserved);
//! * **sentence-start capitalization**: the first letter of a span is upper-cased when the span
//!   starts the input or follows `.`, `!` or `?` (closing/opening quotes and brackets are
//!   transparent). A `...` is not a sentence end, nor are `:` and `;`, nor a dot inside another
//!   span (`3.14`), nor a dot glued between two spans, nor an abbreviation dot
//!   (`LangHooks::abbrev_guard` says keep). A span whose rendering begins with letters copied
//!   from the input (`a1`, `www.example.de`, `v2.0`) is never capitalized;
//! * **consumed-dot restoration**: a span that swallowed a dot (`a.m.`, `15.12.`, `5 Std.`,
//!   `3 Jan.`) gets its dot back iff it ends the input or `LangHooks::sentence_start(right)` is
//!   true;
//! * a space is inserted where a span and a neighbouring letter/digit would otherwise touch
//!   (`#5` -> `number five`, `x` + squared);
//! * remaining U+00A0 group separators become spaces, runs of spaces collapse to one, the ends
//!   are trimmed.

use super::classes::{text_in, Guard, CLOSING_PUNCT, OPENING_PUNCT, SENTENCE_FINAL};
use super::lang::LanguageModule;
use super::scanner::{left_words, right_text, Span};
use super::tokens::{capitalize_first, is_alnum, Token, TokenKind};

/// The no-break space the sanitizer leaves between digits, as a token text.
const NBSP_TEXT: &str = "\u{00A0}";

/// Build the output text.
///
/// `text`/`tokens` are the sanitized text and its tokens, `spans` the (range-combined) spans in
/// order and `rendered[k]` the words the verbalizer produced for `spans[k]` (`""` for a silent
/// span). `line_starts` are the offsets at which input lines began.
pub fn assemble(
    text: &[char],
    tokens: &[Token],
    spans: &[Span],
    rendered: &[String],
    lang: &LanguageModule,
    line_starts: &[usize],
) -> String {
    let mut starts = line_starts.to_vec();
    starts.sort_unstable();
    let mut in_span = vec![false; tokens.len()];
    for sp in spans {
        for flag in in_span.iter_mut().take(sp.end).skip(sp.start) {
            *flag = true;
        }
    }

    let mut pieces = String::new();
    let mut trailing_alnum = false; // the last emitted span text ended with a letter/digit
    let mut i = 0;
    let mut s = 0;
    while i < tokens.len() {
        if s < spans.len() && spans[s].start == i {
            let sp = &spans[s];
            let mut out = rendered[s].clone();
            if !out.is_empty() {
                if !starts_with_copied_letters(tokens, sp, &out) && at_sentence_start(text, tokens, &starts, &in_span, sp, lang) {
                    out = capitalize_first(&out);
                }
                if sp.consumed_dot && restore_dot(text, tokens, &starts, sp, lang) {
                    out.push('.');
                }
                let first = out.chars().next().expect("non-empty rendering");
                if pieces.chars().last().is_some_and(is_alnum) && is_alnum(first) {
                    pieces.push(' ');
                }
                trailing_alnum = out.chars().last().is_some_and(is_alnum);
                pieces.push_str(&out);
            }
            i = sp.end;
            s += 1;
            continue;
        }
        let tok = &tokens[i];
        if tok.kind == TokenKind::Space {
            pieces.push(' ');
            trailing_alnum = false;
        } else {
            let txt: &str = if tok.text == NBSP_TEXT { " " } else { &tok.text };
            let first = txt.chars().next().expect("non-empty token");
            if trailing_alnum && is_alnum(first) {
                pieces.push(' ');
            }
            pieces.push_str(txt);
            trailing_alnum = false;
        }
        i += 1;
    }
    collapse(&pieces)
}

fn collapse(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending = false;
    for ch in text.chars() {
        if ch == ' ' {
            pending = true;
            continue;
        }
        if pending && !out.is_empty() {
            out.push(' ');
        }
        pending = false;
        out.push(ch);
    }
    out
}

/// The rendering begins with the span's first token copied as written (`a1` -> `a one`,
/// `www.example.de`, `v2.0` -> `v two point zero`): those letters keep their case.
fn starts_with_copied_letters(tokens: &[Token], sp: &Span, out: &str) -> bool {
    let first = &tokens[sp.start];
    first.kind == TokenKind::Letter && out.starts_with(first.text.as_str())
}

fn restore_dot(text: &[char], tokens: &[Token], line_starts: &[usize], sp: &Span, lang: &LanguageModule) -> bool {
    let right = right_text(text, tokens, line_starts, sp.end);
    if right.is_empty() {
        return true;
    }
    lang.hooks.sentence_start(&right)
}

fn at_sentence_start(
    text: &[char],
    tokens: &[Token],
    line_starts: &[usize],
    in_span: &[bool],
    sp: &Span,
    lang: &LanguageModule,
) -> bool {
    // `k` walks backwards from the token before the span; `None` = ran off the start.
    let mut k = sp.start.checked_sub(1);
    // opening quotes/brackets and spaces directly before the span are transparent
    while let Some(idx) = k {
        let t = &tokens[idx];
        if t.kind == TokenKind::Space || (t.kind == TokenKind::Punct && text_in(&t.text, OPENING_PUNCT)) {
            k = idx.checked_sub(1);
        } else {
            break;
        }
    }
    let Some(mut idx) = k else {
        return true;
    };
    // closing quotes/brackets after the sentence-final mark are transparent too
    loop {
        let t = &tokens[idx];
        if t.kind == TokenKind::Punct && text_in(&t.text, CLOSING_PUNCT) && !in_span[idx] {
            match idx.checked_sub(1) {
                Some(prev) => idx = prev,
                None => return true,
            }
        } else {
            break;
        }
    }
    let k = idx;
    let t = &tokens[k];
    if t.kind != TokenKind::Punct || !text_in(&t.text, SENTENCE_FINAL) {
        return false;
    }
    if in_span[k] {
        return false;
    }
    if t.text != "." {
        return true;
    }
    // `...` is a pause, not a sentence end
    if k >= 1 && tokens[k - 1].kind == TokenKind::Punct && tokens[k - 1].text == "." {
        return false;
    }
    // a dot glued between two spans with no space after it is a separator, not a sentence end
    if k + 1 == sp.start && k >= 1 && in_span[k - 1] {
        return false;
    }
    // abbreviation dot: `Dr.`, `No.`, `z. B.`
    if k >= 1 && tokens[k - 1].kind == TokenKind::Letter && !in_span[k - 1] {
        let word = format!("{}.", tokens[k - 1].text);
        let left = left_words(tokens, k - 1);
        let right = right_text(text, tokens, line_starts, k + 1);
        if lang.hooks.abbrev_guard(&word, &left, &right) == Guard::KeepDot {
            return false;
        }
    }
    true
}

//! Stage 2b: RANGE combinator (port of `textnorm/ranges.py`). A second pass over the typed
//! spans.
//!
//! Two adjacent numeric spans joined by a dash (attached or spaced) or by a joiner word from
//! `patterns.range` become one `Range` span. The pass also
//!
//! * de-duplicates a unit / currency / percent sign shared by both ends to the right end,
//! * scopes a prefix currency symbol on the left end over the whole range (`$5-10`),
//! * reads both ends of a `dddd-dddd` pair as years when one of them is a year,
//! * turns a bare number next to a date into the day of that date (`March 15-17`,
//!   `3.-5. Mai`) and lets the right end inherit the grammatical case of the left end,
//! * makes the right end of a dot-ordinal pair an ordinal too (`1.-3.`, `1. und 2.`): the dot
//!   after the right number joins the span and is restored by the consumed-dot rule. A
//!   coordinating word from `lexicon.coordinators` joins only such pairs.
//!
//! Joiner words, pair words and coordinators are matched exactly (case-sensitive), like every
//! word list of the language hooks.

use std::collections::{HashMap, HashSet};

use super::classes::*;
use super::lang::{LanguageModule, SpanContext};
use super::scanner::Span;
use super::tokens::{Token, TokenKind};

/// Suffixed ends that may form a range: decades and plurals (`1990s-2000s`, `80s-90s`).
fn rangeable_suffix(kind: SuffixKind) -> bool {
    matches!(kind, SuffixKind::Decade | SuffixKind::Plural)
}

/// `_RANGEABLE` membership (Identifier and Suffixed have their own rules in the callers).
fn rangeable_record(rec: &Record) -> bool {
    matches!(
        rec,
        Record::Cardinal(_)
            | Record::Year(_)
            | Record::Ordinal(_)
            | Record::Decimal(_)
            | Record::Percent(_)
            | Record::Money(_)
            | Record::Measure(_)
            | Record::Date(_)
            | Record::Time(_)
            | Record::Identifier(_)
            | Record::Suffixed(_)
    )
}

fn rangeable_left(rec: &Record) -> bool {
    match rec {
        Record::Identifier(r) => r.parts.last().is_some_and(|p| p.kind == IdentifierPartKind::Digits),
        Record::Date(r) => r.year.is_none(),
        Record::Suffixed(r) => rangeable_suffix(r.suffix.kind),
        _ => rangeable_record(rec),
    }
}

fn rangeable_right(rec: &Record) -> bool {
    match rec {
        Record::Identifier(_) => false,
        Record::Suffixed(r) => rangeable_suffix(r.suffix.kind),
        _ => rangeable_record(rec),
    }
}

/// The plain number of a Measure / Money / Percent end.
fn bare(value: &Num) -> Record {
    if value.frac.is_some() {
        Record::Decimal(Decimal { value: value.clone() })
    } else {
        Record::Cardinal(Cardinal::new(value.clone()))
    }
}

fn is_bare_four_digit(rec: &Record) -> bool {
    match rec {
        Record::Year(_) => true,
        Record::Cardinal(r) => {
            let v = &r.value;
            v.frac.is_none() && !v.grouped && v.sign == Sign::None && v.digits.len() == 4 && !r.forced
        }
        _ => false,
    }
}

/// `replace(rec, case=case)` when the record is cased, still uncased and `case` is set.
fn with_case(mut rec: Record, case: Case) -> Record {
    if rec.is_cased() && rec.case() == Case::None && case != Case::None {
        rec.set_case(case);
    }
    rec
}

fn is_plain_cardinal(rec: &Record) -> bool {
    matches!(rec, Record::Cardinal(r) if r.value.frac.is_none() && r.value.sign == Sign::None)
}

/// `1.-3.` / `1. und 2.`: the left end is a dot ordinal, the right end a plain cardinal
/// directly followed by a dot that no digit continues.
fn dot_ordinal_pair(left: &Record, right: &Record, tokens: &[Token], b: &Span) -> bool {
    let left_is_dot_ordinal = matches!(left, Record::Ordinal(o) if o.suffix == ".");
    if !(left_is_dot_ordinal && is_plain_cardinal(right)) {
        return false;
    }
    if b.end >= tokens.len() || tokens[b.end].kind != TokenKind::Punct || tokens[b.end].text != "." {
        return false;
    }
    b.end + 1 >= tokens.len() || tokens[b.end + 1].kind != TokenKind::Digit
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JoinKind {
    Dash,
    Word,
    /// A coordinating word (`und`, `bzw.`).
    Coord,
}

/// Merge adjacent spans joined by a dash or a joiner word into `Range` spans.
///
/// `tokens` are the tokens of the sanitized text, `spans` the scanner output in order. Returns
/// a new span list of the same kind in which every merged pair is one span whose record is a
/// [`Range`] (ends already unified, see the module docs).
pub fn combine_ranges(tokens: &[Token], spans: Vec<Span>, lang: &LanguageModule) -> Vec<Span> {
    let range_cfg = &lang.patterns.range;
    let joiner_words: HashSet<&str> = range_cfg.joiner_words.iter().map(String::as_str).collect();
    let openers: HashSet<&str> = range_cfg.pair_words.iter().map(|(a, _)| a.as_str()).collect();
    // joiner word -> the openers it closes (several pairs may share a joiner: `between`/`Between`)
    let mut closers: HashMap<&str, HashSet<&str>> = HashMap::new();
    for (a, b) in &range_cfg.pair_words {
        closers.entry(b.as_str()).or_default().insert(a.as_str());
    }
    let coordinators: HashSet<&str> = lang.lexicon.coordinators.iter().map(String::as_str).collect();

    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    let mut spans = spans.into_iter().peekable();
    while let Some(a) = spans.next() {
        if let Some(b) = spans.peek() {
            let joined = joiner_between(tokens, &a, b, &joiner_words, &closers, &coordinators);
            if let Some((mut joiner, joiner_text)) = joined {
                if rangeable_left(&a.record) && rangeable_right(&b.record) {
                    let opener = opener_before(tokens, &a, &openers);
                    let dot_pair = dot_ordinal_pair(&a.record, &b.record, tokens, b);
                    let mut accept = true;
                    if joiner == JoinKind::Coord {
                        // a coordinating word joins dot-ordinal pairs only
                        accept = dot_pair;
                        joiner = JoinKind::Word;
                    } else if joiner == JoinKind::Word {
                        if let Some(closes) = closers.get(joiner_text.as_str()) {
                            if !closes.contains(opener.as_str()) {
                                accept = coordinators.contains(joiner_text.as_str()) && dot_pair;
                            }
                        }
                    }
                    if accept {
                        let b = spans.next().expect("peeked span");
                        let (left, mut right) = unify(a.record.clone(), b.record.clone());
                        let mut end = b.end;
                        let mut consumed_dot = b.consumed_dot;
                        if dot_pair {
                            let value = match &right {
                                Record::Cardinal(c) => c.value.clone(),
                                _ => unreachable!("dot_ordinal_pair guarantees a cardinal right end"),
                            };
                            right = Record::Ordinal(Ordinal { value, case: left.case(), date_day: false, suffix: ".".to_string() });
                            end = b.end + 1;
                            consumed_dot = true;
                        }
                        let joiner = match joiner {
                            JoinKind::Dash => Joiner::Dash,
                            _ => Joiner::Word,
                        };
                        let rec = Range { left: Box::new(left), right: Box::new(right), joiner, joiner_text, opener };
                        let ctx = SpanContext {
                            left: a.ctx.left.clone(),
                            right: b.ctx.right.clone(),
                            line_start: a.ctx.line_start,
                            n_enum_lines: a.ctx.n_enum_lines,
                            range_end: false,
                        };
                        out.push(Span { start: a.start, end, record: Record::Range(rec), ctx, consumed_dot });
                        continue;
                    }
                }
            }
        }
        out.push(a);
    }
    out
}

/// The joiner between two spans: a dash, a joiner or pair word, or a coordinating word (`und`,
/// `bzw.`), with the text as written.
fn joiner_between(
    tokens: &[Token],
    a: &Span,
    b: &Span,
    joiner_words: &HashSet<&str>,
    closers: &HashMap<&str, HashSet<&str>>,
    coordinators: &HashSet<&str>,
) -> Option<(JoinKind, String)> {
    let between = &tokens[a.end..b.start];
    if between.len() == 1 && between[0].kind == TokenKind::Punct && text_in(&between[0].text, RANGE_DASHES) {
        return Some((JoinKind::Dash, between[0].text.clone()));
    }
    if between.len() >= 3 && between[0].kind == TokenKind::Space && between[between.len() - 1].kind == TokenKind::Space {
        let inner = &between[1..between.len() - 1];
        if inner.len() == 1 {
            let mid = &inner[0];
            if mid.kind == TokenKind::Punct && text_in(&mid.text, RANGE_DASHES) {
                return Some((JoinKind::Dash, mid.text.clone()));
            }
            if mid.kind == TokenKind::Letter {
                let word = mid.text.as_str();
                if joiner_words.contains(word) || closers.contains_key(word) {
                    return Some((JoinKind::Word, word.to_string()));
                }
                if coordinators.contains(word) {
                    return Some((JoinKind::Coord, word.to_string()));
                }
            }
        } else if inner.len() == 2 && inner[0].kind == TokenKind::Letter && inner[1].kind == TokenKind::Punct && inner[1].text == "." {
            let word = format!("{}.", inner[0].text);
            if coordinators.contains(word.as_str()) {
                return Some((JoinKind::Coord, word));
            }
        }
    }
    None
}

fn opener_before(tokens: &[Token], a: &Span, openers: &HashSet<&str>) -> String {
    let mut k = a.start;
    while k > 0 && tokens[k - 1].kind == TokenKind::Space {
        k -= 1;
    }
    if k > 0 && tokens[k - 1].kind == TokenKind::Letter && openers.contains(tokens[k - 1].text.as_str()) {
        return tokens[k - 1].text.clone();
    }
    String::new()
}

fn unify(mut left: Record, mut right: Record) -> (Record, Record) {
    // shared unit / percent / currency -> right end only
    match (&left, &right) {
        (Record::Measure(l), Record::Measure(r)) if l.unit == r.unit => {
            left = bare(&l.value);
        }
        (Record::Percent(l), Record::Percent(r)) if l.marker == r.marker => {
            left = bare(&l.value);
        }
        (Record::Money(l), Record::Money(r))
            if l.currency == r.currency && l.value.frac.is_none() && r.value.frac.is_none() && l.minor_only == r.minor_only =>
        {
            left = bare(&l.value);
        }
        (Record::Money(l), Record::Cardinal(Cardinal { value, .. }) | Record::Year(Year { value }))
            if l.position == Position::Prefix && l.value.frac.is_none() && value.frac.is_none() && value.sign == Sign::None =>
        {
            right = Record::Money(Money {
                value: value.clone(),
                currency: l.currency.clone(),
                position: l.position,
                marker: l.marker.clone(),
                minor_only: l.minor_only,
                case: l.case,
            });
            left = bare(&l.value);
        }
        _ => {}
    }
    // dddd-dddd: one class for both ends
    if is_bare_four_digit(&left) && is_bare_four_digit(&right) && (matches!(left, Record::Year(_)) || matches!(right, Record::Year(_))) {
        if let Record::Cardinal(c) = &left {
            left = Record::Year(Year { value: c.value.clone() });
        }
        if let Record::Cardinal(c) = &right {
            right = Record::Year(Year { value: c.value.clone() });
        }
    }
    // a date on one side makes a bare number on the other side a day ordinal
    if let Record::Date(d) = &left {
        if is_plain_cardinal(&right) {
            if let Record::Cardinal(c) = &right {
                right = Record::Ordinal(Ordinal { value: c.value.clone(), case: d.case, date_day: true, suffix: String::new() });
            }
        }
    } else if let Record::Date(d) = &right {
        if is_plain_cardinal(&left) {
            if let Record::Cardinal(c) = &left {
                let case = if left.case() == Case::None { d.case } else { left.case() };
                left = Record::Ordinal(Ordinal { value: c.value.clone(), case, date_day: true, suffix: String::new() });
            }
        } else if let Record::Ordinal(o) = &left {
            let mut o = o.clone();
            o.date_day = true;
            left = Record::Ordinal(o);
        }
    }
    // the right end inherits the case of the left context
    let right = with_case(right, left.case());
    (left, right)
}

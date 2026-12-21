//! German number spelling: cardinals, ordinal stems and year forms (port of
//! `textnorm/lang/de/numbers.py`).
//!
//! Everything here is table driven from `lexicon.json` (`ones`, `one_bound`, `tens`, `hundred`,
//! `thousand`, `and`, `scale_words`, `ordinal_stems`, `ordinal_suffix_lt20`,
//! `ordinal_suffix_ge20`). A cardinal below one million is one word
//! (`viertausendsiebenhunderteinundzwanzig`); scale words from one million up are separate
//! words (`zwei Millionen fünfhunderttausend`).
//!
//! `lead_ein` controls the leading `ein` before `hundert`/`tausend` at the very start of a
//! word: `eintausend` (default) versus `tausend` inside hyphen compounds and suffixed forms
//! (`Hundert-Meter-Lauf`, `hundertprozentig`). An inner one is always `ein`
//! (`eintausendeinhundert`).
//!
//! Numbers are `u128`: the reference works with unbounded Python integers, and the scanner
//! never hands the verbalizer more than fifteen digits plus a scale exponent of at most
//! twelve, so the arithmetic below cannot overflow for any record the core produces;
//! [`parse_int`] saturates on longer digit strings instead of panicking.

use std::collections::BTreeMap;

use super::{DeExtra, ScaleWord};

/// `int(digits)` of the reference for a digit string, `0` for `""`; saturates at `u128::MAX`.
pub fn parse_int(digits: &str) -> u128 {
    let mut n: u128 = 0;
    for ch in digits.chars() {
        let d = ch.to_digit(10).unwrap_or(0) as u128;
        n = n.saturating_mul(10).saturating_add(d);
    }
    n
}

/// `10 ** exp` saturating at `u128::MAX`.
pub fn pow10(exp: i32) -> u128 {
    if exp < 0 {
        return 1;
    }
    10u128.saturating_pow(exp as u32)
}

/// Table-driven spelling of German numbers (`NumberWords` in the reference).
pub struct NumberWords {
    pub ones: Vec<String>,
    pub one_bound: String,
    tens: BTreeMap<String, String>,
    hundred: String,
    thousand: String,
    conj: String,
    /// `scale_words` sorted by descending exponent.
    scales: Vec<ScaleWord>,
    ordinal_stems: BTreeMap<String, String>,
    suffix_lt20: String,
    suffix_ge20: String,
}

impl NumberWords {
    pub fn new(extra: &DeExtra) -> Self {
        let mut scales = extra.scale_words.clone();
        scales.sort_by_key(|s| std::cmp::Reverse(s.exp));
        NumberWords {
            ones: extra.ones.clone(),
            one_bound: extra.one_bound.clone(),
            tens: extra.tens.clone(),
            hundred: extra.hundred.clone(),
            thousand: extra.thousand.clone(),
            conj: extra.and.clone(),
            scales,
            ordinal_stems: extra.ordinal_stems.clone(),
            suffix_lt20: extra.ordinal_suffix_lt20.clone(),
            suffix_ge20: extra.ordinal_suffix_ge20.clone(),
        }
    }

    /// `scale_by_exp.get(exp)` of the reference.
    pub fn scale_by_exp(&self, exp: i32) -> Option<&ScaleWord> {
        self.scales.iter().find(|s| s.exp == exp)
    }

    fn one(&self, idx: usize) -> &str {
        self.ones.get(idx).map(String::as_str).unwrap_or("")
    }

    // -- cardinals ---------------------------------------------------------------------------

    /// Words for a non-negative integer. `final_` is false when the number continues inside a
    /// larger word (`ein` instead of `eins` for 1).
    pub fn cardinal(&self, n: u128, lead_ein: bool, final_: bool) -> String {
        if n == 0 {
            return self.one(0).to_string();
        }
        if n == 1 {
            return if final_ { self.one(1).to_string() } else { self.one_bound.clone() };
        }
        if n < 1_000_000 {
            return self.below_million(n, lead_ein, final_);
        }
        let mut parts: Vec<String> = Vec::new();
        let mut first = true;
        for scale in &self.scales {
            let count = (n / pow10(scale.exp)) % 1000;
            if count == 0 {
                continue;
            }
            if count == 1 {
                parts.push(scale.one.clone());
            } else {
                let head = self.below_thousand(count, if first { lead_ein } else { true }, false);
                parts.push(format!("{head} {}", scale.many));
            }
            first = false;
        }
        let rest = n % 1_000_000;
        if rest != 0 {
            parts.push(self.below_million(rest, true, final_));
        }
        parts.join(" ")
    }

    fn below_million(&self, n: u128, lead_ein: bool, final_: bool) -> String {
        let thousands = n / 1000;
        let rest = n % 1000;
        let mut word = String::new();
        if thousands != 0 {
            if thousands == 1 {
                if lead_ein {
                    word.push_str(&self.one_bound);
                }
                word.push_str(&self.thousand);
            } else {
                word = self.below_thousand(thousands, lead_ein, false) + &self.thousand;
            }
        }
        if rest != 0 {
            word.push_str(&self.below_thousand(rest, if thousands != 0 { true } else { lead_ein }, final_));
        }
        word
    }

    fn below_thousand(&self, n: u128, lead_ein: bool, final_: bool) -> String {
        let h = n / 100;
        let r = n % 100;
        let mut word = String::new();
        if h != 0 {
            if h == 1 {
                if lead_ein {
                    word.push_str(&self.one_bound);
                }
                word.push_str(&self.hundred);
            } else {
                word = self.one(h as usize).to_string() + &self.hundred;
            }
        }
        if r != 0 {
            word.push_str(&self.below_hundred(r, final_));
        }
        word
    }

    fn below_hundred(&self, n: u128, final_: bool) -> String {
        if n == 1 {
            return if final_ { self.one(1).to_string() } else { self.one_bound.clone() };
        }
        if n < 20 {
            return self.one(n as usize).to_string();
        }
        let t = n / 10;
        let u = n % 10;
        let tens = self.tens.get(&t.to_string()).map(String::as_str).unwrap_or("");
        if u == 0 {
            return tens.to_string();
        }
        let unit = if u == 1 { self.one_bound.as_str() } else { self.one(u as usize) };
        format!("{unit}{}{tens}", self.conj)
    }

    // -- ordinals ----------------------------------------------------------------------------

    /// Stem without ending: `erst`, `zweit`, `zwanzigst`, `einhunderterst`.
    pub fn ordinal_stem(&self, n: u128, lead_ein: bool) -> String {
        if n < 20 {
            if let Some(stem) = self.ordinal_stems.get(&n.to_string()) {
                return stem.clone();
            }
            return self.one(n as usize).to_string() + &self.suffix_lt20;
        }
        let last = n % 100;
        if (1..20).contains(&last) {
            let head = self.cardinal(n - last, lead_ein, false);
            return head + &self.ordinal_stem(last, true);
        }
        self.cardinal(n, lead_ein, false) + &self.suffix_ge20
    }

    // -- years -------------------------------------------------------------------------------

    /// `1066` -> `tausendsechsundsechzig`, `1999` -> `neunzehnhundertneunundneunzig`,
    /// `2019` -> `zweitausendneunzehn` (cardinal).
    pub fn year(&self, y: u128) -> String {
        if (1000..=1099).contains(&y) {
            let rest = y - 1000;
            let tail = if rest != 0 { self.below_hundred(rest, true) } else { String::new() };
            return self.thousand.clone() + &tail;
        }
        if (1100..=1999).contains(&y) {
            let hh = y / 100;
            let rest = y % 100;
            let tail = if rest != 0 { self.below_hundred(rest, true) } else { String::new() };
            return self.below_hundred(hh, false) + &self.hundred + &tail;
        }
        self.cardinal(y, true, true)
    }

    // -- digits ------------------------------------------------------------------------------

    /// One digit character -> its word.
    pub fn digit(&self, ch: char) -> &str {
        match ch.to_digit(10) {
            Some(d) => self.one(d as usize),
            None => "",
        }
    }
}

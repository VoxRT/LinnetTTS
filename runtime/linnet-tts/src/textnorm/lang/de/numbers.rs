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
//! The reference works with unbounded Python integers, and a digit run of any length can reach
//! the verbalizer (`1234567890123456789012345678901234567890 km` is a MEASURE). Numbers are
//! therefore kept as decimal digit strings ([`Nat`]) and the few operations the spelling needs
//! (`(n // 10**exp) % 1000`, `n % 10**k`, `n * 10**exp`) are done on the digits, so that the
//! result is the reference's for every length: digits above the largest scale word are dropped
//! by `% 1000` exactly as there.

use std::collections::BTreeMap;

use super::{DeExtra, ScaleWord};

/// A non-negative integer of any length as its canonical decimal digits (`"0"` for zero, no
/// leading zeros): `int(digits)` of the reference, which has no upper bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nat(String);

impl Nat {
    /// `int(digits)` for an ASCII digit string; `0` for `""`, and a non-digit (which the
    /// scanner never passes) counts as `0`.
    pub fn parse(digits: &str) -> Nat {
        let canonical: String = digits
            .chars()
            .map(|ch| if ch.is_ascii_digit() { ch } else { '0' })
            .skip_while(|&ch| ch == '0')
            .collect();
        if canonical.is_empty() {
            Nat("0".to_string())
        } else {
            Nat(canonical)
        }
    }

    pub fn from_u64(n: u64) -> Nat {
        Nat(n.to_string())
    }

    pub fn is_zero(&self) -> bool {
        self.0 == "0"
    }

    pub fn is_one(&self) -> bool {
        self.0 == "1"
    }

    /// The value when it has at most eighteen digits (fits `u64`), else `None`.
    pub fn small(&self) -> Option<u64> {
        if self.0.len() <= 18 {
            self.0.parse().ok()
        } else {
            None
        }
    }

    /// `n * 10**exp`; `exp <= 0` leaves the number unchanged.
    pub fn times_pow10(&self, exp: i32) -> Nat {
        if self.is_zero() || exp <= 0 {
            return self.clone();
        }
        let mut digits = self.0.clone();
        digits.extend(std::iter::repeat_n('0', exp as usize));
        Nat(digits)
    }

    /// `(n // 10**exp) % 1000`: the three digits that end `exp` places before the last one.
    pub fn group(&self, exp: i32) -> u64 {
        let exp = exp.max(0) as usize;
        let len = self.0.len();
        if exp >= len {
            return 0;
        }
        let end = len - exp;
        let start = end.saturating_sub(3);
        self.0[start..end].parse().unwrap_or(0)
    }

    /// `n % 10**k` for `k <= 18`: the last `k` digits.
    pub fn low(&self, k: usize) -> u64 {
        let start = self.0.len().saturating_sub(k);
        self.0[start..].parse().unwrap_or(0)
    }

    /// `n - n % 10**k`: the last `k` digits replaced by zeros.
    pub fn without_low(&self, k: usize) -> Nat {
        let len = self.0.len();
        if k >= len {
            return Nat("0".to_string());
        }
        let mut digits = self.0[..len - k].to_string();
        digits.extend(std::iter::repeat_n('0', k));
        Nat(digits)
    }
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
    pub fn cardinal(&self, n: &Nat, lead_ein: bool, final_: bool) -> String {
        if n.is_zero() {
            return self.one(0).to_string();
        }
        if n.is_one() {
            return if final_ { self.one(1).to_string() } else { self.one_bound.clone() };
        }
        if let Some(value) = n.small() {
            if value < 1_000_000 {
                return self.below_million(value, lead_ein, final_);
            }
        }
        let mut parts: Vec<String> = Vec::new();
        let mut first = true;
        for scale in &self.scales {
            let count = n.group(scale.exp);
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
        let rest = n.low(6);
        if rest != 0 {
            parts.push(self.below_million(rest, true, final_));
        }
        parts.join(" ")
    }

    fn below_million(&self, n: u64, lead_ein: bool, final_: bool) -> String {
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

    fn below_thousand(&self, n: u64, lead_ein: bool, final_: bool) -> String {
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

    fn below_hundred(&self, n: u64, final_: bool) -> String {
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
    pub fn ordinal_stem(&self, n: &Nat, lead_ein: bool) -> String {
        if let Some(value) = n.small() {
            if value < 20 {
                if let Some(stem) = self.ordinal_stems.get(&value.to_string()) {
                    return stem.clone();
                }
                return self.one(value as usize).to_string() + &self.suffix_lt20;
            }
        }
        let last = n.low(2);
        if (1..20).contains(&last) {
            let head = self.cardinal(&n.without_low(2), lead_ein, false);
            return head + &self.ordinal_stem(&Nat::from_u64(last), true);
        }
        self.cardinal(n, lead_ein, false) + &self.suffix_ge20
    }

    // -- years -------------------------------------------------------------------------------

    /// `1066` -> `tausendsechsundsechzig`, `1999` -> `neunzehnhundertneunundneunzig`,
    /// `2019` -> `zweitausendneunzehn` (cardinal).
    pub fn year(&self, y: &Nat) -> String {
        if let Some(value) = y.small() {
            if (1000..=1099).contains(&value) {
                let rest = value - 1000;
                let tail = if rest != 0 { self.below_hundred(rest, true) } else { String::new() };
                return self.thousand.clone() + &tail;
            }
            if (1100..=1999).contains(&value) {
                let hh = value / 100;
                let rest = value % 100;
                let tail = if rest != 0 { self.below_hundred(rest, true) } else { String::new() };
                return self.below_hundred(hh, false) + &self.hundred + &tail;
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textnorm::data::load_tables;

    fn words() -> NumberWords {
        let (_, lexicon) = load_tables("de").expect("de tables");
        NumberWords::new(&lexicon.extra_as::<DeExtra>().expect("de extra"))
    }

    #[test]
    fn nat_digit_arithmetic() {
        let n = Nat::parse("1234567890123456789012345678901234567890");
        assert_eq!(n.group(12), 678);
        assert_eq!(n.group(9), 901);
        assert_eq!(n.group(6), 234);
        assert_eq!(n.group(39), 1);
        assert_eq!(n.group(40), 0);
        assert_eq!(n.low(6), 567_890);
        assert_eq!(n.low(2), 90);
        assert_eq!(n.small(), None);
        assert_eq!(Nat::parse("0012").small(), Some(12));
        assert_eq!(Nat::parse(""), Nat::from_u64(0));
        assert_eq!(Nat::parse("000"), Nat::from_u64(0));
        assert_eq!(Nat::parse("7").times_pow10(3), Nat::from_u64(7000));
        assert_eq!(Nat::parse("0").times_pow10(3), Nat::from_u64(0));
        assert_eq!(Nat::parse("1234567").without_low(2), Nat::from_u64(1_234_500));
        assert_eq!(Nat::parse("12").without_low(2), Nat::from_u64(0));
        assert!(Nat::parse("1").is_one() && Nat::parse("0").is_zero());
    }

    #[test]
    fn cardinals_of_any_length() {
        let w = words();
        assert_eq!(w.cardinal(&Nat::parse("0"), true, true), "null");
        assert_eq!(w.cardinal(&Nat::parse("1"), true, true), "eins");
        assert_eq!(w.cardinal(&Nat::parse("1"), true, false), "ein");
        assert_eq!(w.cardinal(&Nat::parse("4721"), true, true), "viertausendsiebenhunderteinundzwanzig");
        assert_eq!(w.cardinal(&Nat::parse("1100"), false, true), "tausendeinhundert");
        assert_eq!(w.cardinal(&Nat::parse("2500000"), true, true), "zwei Millionen fünfhunderttausend");
        // digits above the largest scale word fall away, as `(n // 10**exp) % 1000` does
        assert_eq!(
            w.cardinal(&Nat::parse("1234567890123456789012345678901234567890"), true, true),
            "sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen \
             fünfhundertsiebenundsechzigtausendachthundertneunzig"
        );
        assert_eq!(
            w.ordinal_stem(&Nat::parse("1234567890123456789012345678901234567890"), true),
            "sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen \
             fünfhundertsiebenundsechzigtausendachthundertneunzigst"
        );
        assert_eq!(w.ordinal_stem(&Nat::parse("101"), true), "einhunderterst");
        assert_eq!(w.ordinal_stem(&Nat::parse("20"), true), "zwanzigst");
        assert_eq!(w.year(&Nat::parse("1066")), "tausendsechsundsechzig");
        assert_eq!(w.year(&Nat::parse("1999")), "neunzehnhundertneunundneunzig");
        assert_eq!(w.year(&Nat::parse("2019")), "zweitausendneunzehn");
    }
}

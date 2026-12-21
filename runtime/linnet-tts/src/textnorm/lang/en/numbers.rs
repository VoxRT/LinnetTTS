//! Number words for English (port of `textnorm/lang/en/numbers.py`).
//!
//! Pure functions over digit strings (ASCII `0-9` only) and the lexicon tables. Every result is
//! a run of lower-case words separated by single spaces: US style, no hyphen inside a compound
//! numeral and no `and` inside a cardinal (`one hundred twenty three`).

use std::collections::BTreeMap;

use super::EnExtra;

/// The no-break space the scanner may leave inside a grouped number.
pub const NBSP: char = '\u{A0}';

/// Punctuation stripped from the end of a word before a table lookup (`TRAILING_PUNCT`).
pub const TRAILING_PUNCT: &[char] = &['.', ',', ';', ':', '!', '?', ')', '"', '\u{201D}', '\u{2019}', '\''];

/// Cardinals, ordinals, year pairs, digit strings and plurals from the `en` lexicon.
#[derive(Debug, Clone)]
pub struct NumberWords {
    /// zero .. nineteen
    pub ones: Vec<String>,
    /// `"2"` -> twenty .. `"9"` -> ninety
    pub tens: BTreeMap<String, String>,
    /// `""`, thousand, million, ...
    pub scale_words: Vec<String>,
    pub hundred: String,
    pub ordinal_irregular: BTreeMap<String, String>,
    pub zero: String,
    pub oh: String,
}

impl NumberWords {
    pub fn new(extra: &EnExtra) -> Self {
        NumberWords {
            ones: extra.ones.clone(),
            tens: extra.tens.clone(),
            scale_words: extra.scale_words.clone(),
            hundred: extra.hundred.clone(),
            ordinal_irregular: extra.ordinal_irregular.clone(),
            zero: extra.digit_zero.clone(),
            oh: extra.digit_oh.clone(),
        }
    }

    /// `self.ones[index]`; `""` outside the table (the reference would raise on bad data).
    pub fn one(&self, index: usize) -> &str {
        self.ones.get(index).map(String::as_str).unwrap_or("")
    }

    fn ten(&self, tens: u32) -> &str {
        self.tens.get(&tens.to_string()).map(String::as_str).unwrap_or("")
    }

    fn scale(&self, index: usize) -> &str {
        self.scale_words.get(index).map(String::as_str).unwrap_or("")
    }

    // -- cardinals ---------------------------------------------------------------------------

    /// `"1234"` -> `one thousand two hundred thirty four`; `"0"` -> `zero`. A run longer than
    /// the scale table is read digit by digit.
    pub fn cardinal(&self, digits: &str) -> String {
        let stripped = digits.trim_start_matches('0');
        if stripped.is_empty() {
            return self.zero.clone();
        }
        let chars: Vec<char> = stripped.chars().collect();
        let mut groups: Vec<u32> = Vec::new();
        let mut end = chars.len();
        while end > 0 {
            let start = end.saturating_sub(3);
            groups.push(int(&chars[start..end]));
            end = start;
        }
        if groups.len() > self.scale_words.len() {
            return self.digit_by_digit(digits);
        }
        let mut words: Vec<String> = Vec::new();
        for idx in (0..groups.len()).rev() {
            let group = groups[idx];
            if group == 0 {
                continue;
            }
            words.extend(self.below_thousand(group));
            if idx > 0 {
                words.push(self.scale(idx).to_string());
            }
        }
        words.join(" ")
    }

    fn below_thousand(&self, value: u32) -> Vec<String> {
        let mut words: Vec<String> = Vec::new();
        let (hundreds, rest) = (value / 100, value % 100);
        if hundreds > 0 {
            words.push(self.one(hundreds as usize).to_string());
            words.push(self.hundred.clone());
        }
        if rest >= 20 {
            let (tens, ones) = (rest / 10, rest % 10);
            words.push(self.ten(tens).to_string());
            if ones > 0 {
                words.push(self.one(ones as usize).to_string());
            }
        } else if rest > 0 {
            words.push(self.one(rest as usize).to_string());
        }
        words
    }

    /// Power of ten -> scale word (`3` -> thousand, `6` -> million). An exponent that is not a
    /// multiple of three or lies outside the table is read as a cardinal power of ten.
    pub fn scale_word(&self, exp: i32) -> String {
        if exp.rem_euclid(3) == 0 {
            let index = exp.div_euclid(3);
            if index > 0 && (index as usize) < self.scale_words.len() {
                return self.scale(index as usize).to_string();
            }
        }
        let zeros = "0".repeat(exp.max(0) as usize);
        self.cardinal(&format!("1{zeros}"))
    }

    // -- digits ------------------------------------------------------------------------------

    /// `"007"` -> `zero zero seven`.
    pub fn digit_by_digit(&self, digits: &str) -> String {
        digits
            .chars()
            .map(|ch| if ch == '0' { self.zero.as_str() } else { self.one(ch.to_digit(10).unwrap_or(0) as usize) })
            .collect::<Vec<_>>()
            .join(" ")
    }

    // -- years and four-digit codes ----------------------------------------------------------

    /// Four digits `AB CD` read in pairs: `1999` -> `nineteen ninety nine`, `1900` ->
    /// `nineteen hundred`, `2000` -> `two thousand`, `2005` -> `two thousand five`, `1905` ->
    /// `nineteen oh five`, `2010` -> `twenty ten`. Any other length is a cardinal; a leading
    /// zero makes the run digit by digit.
    pub fn year(&self, digits: &str) -> String {
        let chars: Vec<char> = digits.chars().collect();
        if chars.len() != 4 {
            return self.cardinal(digits);
        }
        if chars[0] == '0' {
            return self.digit_by_digit(digits);
        }
        let ab: String = chars[..2].iter().collect();
        let cd: String = chars[2..].iter().collect();
        let thousands = chars[1] == '0';
        let digit = |ch: char| self.one(ch.to_digit(10).unwrap_or(0) as usize);
        if cd == "00" {
            if thousands {
                return format!("{} {}", digit(chars[0]), self.scale(1));
            }
            return format!("{} {}", self.cardinal(&ab), self.hundred);
        }
        if chars[2] == '0' {
            if thousands {
                return format!("{} {} {}", digit(chars[0]), self.scale(1), digit(chars[3]));
            }
            return format!("{} {} {}", self.cardinal(&ab), self.oh, digit(chars[3]));
        }
        format!("{} {}", self.cardinal(&ab), self.cardinal(&cd))
    }

    // -- derived forms -----------------------------------------------------------------------

    /// Cardinal words -> ordinal words by changing the last word: irregular table, `y` ->
    /// `ieth`, else `+th` (`twenty one` -> `twenty first`, `forty` -> `fortieth`).
    pub fn ordinal_of(&self, words: &str) -> String {
        let mut parts: Vec<String> = words.split(' ').map(str::to_string).collect();
        let last_index = parts.len() - 1;
        let last = parts[last_index].clone();
        if let Some(irregular) = self.ordinal_irregular.get(&last) {
            parts[last_index] = irregular.clone();
        } else if let Some(stem) = last.strip_suffix('y') {
            parts[last_index] = format!("{stem}ieth");
        } else {
            parts[last_index] = format!("{last}th");
        }
        parts.join(" ")
    }

    pub fn ordinal(&self, digits: &str) -> String {
        self.ordinal_of(&self.cardinal(digits))
    }

    /// Cardinal words -> plural noun (`ninety` -> `nineties`, `hundred` -> `hundreds`). A round
    /// number loses its leading `one` (`one hundred` -> `hundreds`).
    pub fn plural_of(&self, words: &str) -> String {
        let mut parts: Vec<String> = words.split(' ').map(str::to_string).collect();
        if parts.len() == 2 && parts[0] == self.one(1) {
            parts.remove(0);
        }
        let last_index = parts.len() - 1;
        let last = parts[last_index].clone();
        if let Some(stem) = last.strip_suffix('y') {
            parts[last_index] = format!("{stem}ies");
        } else {
            parts[last_index] = format!("{last}s");
        }
        parts.join(" ")
    }
}

/// `int()` of a short ASCII digit slice (at most three digits here; saturates on bad input).
fn int(digits: &[char]) -> u32 {
    let mut value: u32 = 0;
    for ch in digits {
        let d = ch.to_digit(10).unwrap_or(0);
        value = value.saturating_mul(10).saturating_add(d);
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textnorm::data::load_tables;

    fn words() -> NumberWords {
        let (_, lexicon) = load_tables("en").expect("en tables");
        NumberWords::new(&lexicon.extra_as::<EnExtra>().expect("en extra"))
    }

    #[test]
    fn cardinals() {
        let w = words();
        assert_eq!(w.cardinal("0"), "zero");
        assert_eq!(w.cardinal("000"), "zero");
        assert_eq!(w.cardinal("1234"), "one thousand two hundred thirty four");
        assert_eq!(w.cardinal("1000000"), "one million");
        assert_eq!(w.cardinal("0012"), "twelve");
        assert_eq!(
            w.cardinal("1000000000000000"),
            "one zero zero zero zero zero zero zero zero zero zero zero zero zero zero zero"
        );
        assert_eq!(w.scale_word(3), "thousand");
        assert_eq!(w.scale_word(2), "one hundred");
        assert_eq!(w.scale_word(15), "one zero zero zero zero zero zero zero zero zero zero zero zero zero zero zero");
    }

    #[test]
    fn years_and_derived_forms() {
        let w = words();
        assert_eq!(w.year("1999"), "nineteen ninety nine");
        assert_eq!(w.year("1900"), "nineteen hundred");
        assert_eq!(w.year("2000"), "two thousand");
        assert_eq!(w.year("2005"), "two thousand five");
        assert_eq!(w.year("1905"), "nineteen oh five");
        assert_eq!(w.year("2010"), "twenty ten");
        assert_eq!(w.year("0999"), "zero nine nine nine");
        assert_eq!(w.year("99"), "ninety nine");
        assert_eq!(w.ordinal("21"), "twenty first");
        assert_eq!(w.ordinal("40"), "fortieth");
        assert_eq!(w.ordinal("12"), "twelfth");
        assert_eq!(w.ordinal_of(""), "th");
        assert_eq!(w.plural_of("ninety"), "nineties");
        assert_eq!(w.plural_of("one hundred"), "hundreds");
        assert_eq!(w.plural_of("two hundred"), "two hundreds");
        assert_eq!(w.digit_by_digit("007"), "zero zero seven");
    }
}

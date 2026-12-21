//! Regressions of the text normalizer that the golden vectors do not cover (mirror of the
//! matching block of `tests/textnorm/test_regressions.py`): behaviour pinned by a review finding
//! of the Rust port. Every expected string is the Python reference's output and a fixed point.

use linnet_tts::textnorm::normalize;

fn check(lang: &str, text: &str, expected: &str) {
    let out = normalize(text, lang, false).unwrap_or_else(|e| panic!("{lang}: {e}"));
    assert_eq!(out, expected, "{lang}: {text:?}");
    let again = normalize(&out, lang, false).unwrap_or_else(|e| panic!("{lang}: {e}"));
    assert_eq!(again, out, "{lang}: not a fixed point: {out:?}");
}

/// Digit runs beyond 128 bits (39 digits and more). The German spelling works on the digit
/// string, as the reference does with its unbounded integers: the groups above the largest
/// scale word fall away (`(n // 10**exp) % 1000`) and the rest is read as usual. English reads
/// such runs digit by digit.
const LONG_DIGIT_RUNS: &[(&str, &str, &str)] = &[
    (
        "de",
        "1234567890123456789012345678901234567890 km",
        "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Kilometer",
    ),
    (
        "de",
        "1234567890123456789012345678901234567890 €",
        "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Euro",
    ),
    (
        "de",
        "1234567890123456789012345678901234567890 %",
        "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Prozent",
    ),
    (
        "de",
        "1234567890123456789012345678901234567890,50 €",
        "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Euro fünfzig",
    ),
    (
        "de",
        "1234567890123456789012345678901234567890 Mio.",
        "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Millionen.",
    ),
    (
        "de",
        "1234567890123456789012345678901234567890er",
        "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunziger",
    ),
    (
        "de",
        "1234567890123456789012345678901234567890prozentig",
        "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzigprozentig",
    ),
    (
        "de",
        "am 1234567890123456789012345678901234567890. Mai",
        "am sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzigsten Mai",
    ),
    (
        "de",
        "999999999999999999999999999999999999999 km",
        "Neunhundertneunundneunzig Billionen neunhundertneunundneunzig Milliarden neunhundertneunundneunzig Millionen neunhundertneunundneunzigtausendneunhundertneunundneunzig Kilometer",
    ),
    (
        "de",
        "999999999999999999999999999999999999999 €",
        "Neunhundertneunundneunzig Billionen neunhundertneunundneunzig Milliarden neunhundertneunundneunzig Millionen neunhundertneunundneunzigtausendneunhundertneunundneunzig Euro",
    ),
    (
        "de",
        "999999999999999999999999999999999999999 %",
        "Neunhundertneunundneunzig Billionen neunhundertneunundneunzig Milliarden neunhundertneunundneunzig Millionen neunhundertneunundneunzigtausendneunhundertneunundneunzig Prozent",
    ),
    (
        "en",
        "1234567890123456789012345678901234567890 km",
        "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero kilometers",
    ),
    (
        "en",
        "$1234567890123456789012345678901234567890.50",
        "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero dollars and fifty cents",
    ),
    (
        "en",
        "1234567890123456789012345678901234567890%",
        "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero percent",
    ),
    (
        "en",
        "1234567890123456789012345678901234567890th",
        "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zeroth",
    ),
    (
        "en",
        "999999999999999999999999999999999999999 km",
        "Nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine kilometers",
    ),
];

#[test]
fn textnorm_long_digit_runs() {
    for (lang, text, expected) in LONG_DIGIT_RUNS {
        check(lang, text, expected);
    }
}

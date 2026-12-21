"""Regressions from the code review of the text normalizer (rounds 1 and 2).

The golden vectors are frozen; behaviour fixed by a review finding is pinned here instead.
Each test names the finding it covers. Every expected output is also checked to be a fixed
point of the normalizer (invariant 3).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from linnet_tts_torch.textnorm import Normalizer, SpanFinder, available_languages, normalize, sanitize, tokenize
from linnet_tts_torch.textnorm.lang import get_language

DATA = Path(__file__).resolve().parents[2] / "python" / "linnet_tts_torch" / "textnorm" / "data"


def _check(lang: str, text: str, expected: str) -> None:
    out = normalize(text, lang)
    assert out == expected, (lang, text, out)
    assert normalize(out, lang) == out, ("not a fixed point", lang, out)


# ---------------------------------------------------------------- r2-F1: arithmetic row crash
@pytest.mark.parametrize("lang,text,expected", [
    ("en", "(3 - 2)", "(Three to two)"),
    ("en", "3.5 - 2", "Three point five to two"),
    ("en", "$5 - 3", "Five to three dollars"),
    ("en", "1,000 - 500", "One thousand to five hundred"),
    ("de", "3,5 - 2", "Drei Komma fünf bis zwei"),
    ("en", "5 - 3 = 2", "Five minus three equals two"),
    ("en", "10 - 2.5 = 7.5", "Ten minus two point five equals seven point five"),
    ("de", "1.000 - 500 = 500", "Eintausend minus fünfhundert gleich fünfhundert"),
])
def test_row_operator_with_separators_does_not_crash(lang: str, text: str, expected: str) -> None:
    _check(lang, text, expected)


# ---------------------------------------------------------------- r2-F2: consumed dot of abbreviations
@pytest.mark.parametrize("lang,text,expected", [
    ("en", "Born on 3 Jan.", "Born on the third of January."),
    ("en", "Born on 3 Jan. He left.", "Born on the third of January. He left."),
    ("en", "Born on 3 Jan. 2020.", "Born on the third of January twenty twenty."),
    ("de", "Er kam am 3. Okt. Dann ging er.", "Er kam am dritten Oktober. Dann ging er."),
    ("de", "Am 3. Okt. in Köln.", "Am dritten Oktober in Köln."),
    ("de", "8 Ct.", "Acht Cent."),
    ("de", "Es kostet 8 Ct. Das ist billig.", "Es kostet acht Cent. Das ist billig."),
])
def test_consumed_dot_restored_for_dotted_abbreviations(lang: str, text: str, expected: str) -> None:
    _check(lang, text, expected)


# ---------------------------------------------------------------- r1-M4: no language literals in the core
def test_ampm_values_come_from_the_lexicon() -> None:
    from linnet_tts_torch.textnorm.classes import AMPM_VALUES

    lexicon = get_language("en").lexicon
    assert set(lexicon["ampm"].values()) == AMPM_VALUES
    assert lexicon["ampm_spoken"] == {"am": "A M", "pm": "P M"}
    _check("en", "It is 4 pm.", "It is four P M.")
    _check("en", "It is 4:30 a.m. Then we go.", "It is four thirty A M. Then we go.")


@pytest.mark.parametrize("lang", available_languages())
def test_letter_operator_and_host_prefix_are_data(lang: str) -> None:
    module = get_language(lang)
    assert "x" in module.patterns["year"]["non_year_operators"]
    assert module.patterns["electronic"]["host_prefixes"] == ["www"]


def test_x_operator_reads_from_symbols_table() -> None:
    _check("en", "4x4", "Four by four")
    _check("de", "4x4", "Vier mal vier")
    _check("en", "a 1920x1080 screen", "a one thousand nine hundred twenty by one thousand eighty screen")


# ---------------------------------------------------------------- r1-5: SpanContext.right is capped
def test_right_context_is_three_words() -> None:
    lang = get_language("en")
    sanitized = sanitize("5 alpha beta gamma delta epsilon")
    tokens = tokenize(sanitized.text)
    spans = SpanFinder(lang).find(sanitized.text, tokens, sanitized.line_starts)
    assert spans[0].ctx.right == "alpha beta gamma"
    sanitized = sanitize("5\nnext line")
    tokens = tokenize(sanitized.text)
    spans = SpanFinder(lang).find(sanitized.text, tokens, sanitized.line_starts)
    assert spans[0].ctx.right == ""


# ---------------------------------------------------------------- r1-6: case_hint(left, cls) and Measure.case
def test_measure_dative_through_case_hint() -> None:
    _check("de", "vor 1 Jahr", "vor einem Jahr")
    _check("de", "seit 1 Woche", "seit einer Woche")
    _check("de", "1 Jahr", "Ein Jahr")
    _check("de", "Es dauert 1 Jahr.", "Es dauert ein Jahr.")
    hooks = get_language("de").hooks
    from linnet_tts_torch.textnorm.classes import CASE_DAT, CASE_NONE, CLS_MEASURE, CLS_ORDINAL
    assert hooks.case_hint(("vor",), CLS_MEASURE) == CASE_DAT
    assert hooks.case_hint(("die",), CLS_MEASURE) == CASE_NONE
    assert hooks.case_hint(("am",), CLS_ORDINAL) == CASE_DAT
    assert get_language("en").hooks.case_hint(("the",), CLS_ORDINAL) == CASE_NONE


def test_verbalizer_constructors_are_uniform() -> None:
    for lang in available_languages():
        module = get_language(lang)
        rebuilt = type(module.verbalizer)(module.patterns, module.lexicon)
        assert type(rebuilt) is type(module.verbalizer)
        assert not hasattr(module.hooks, "measure_dative")


# ---------------------------------------------------------------- r1-7: apostrophe decades
@pytest.mark.parametrize("text,expected", [
    ("1990's", "Nineteen nineties"),
    ("1990’s", "Nineteen nineties"),
    ("the 1990's were loud", "the nineteen nineties were loud"),
    ("5's", "Fives"),
    ("'90s", "Nineties"),
])
def test_apostrophe_s_decade(text: str, expected: str) -> None:
    _check("en", text, expected)


def test_apostrophe_s_leaves_german_alone() -> None:
    assert normalize("1990's", "de") == "Neunzehnhundertneunzig's"


# ---------------------------------------------------------------- r1-8: capitalization
@pytest.mark.parametrize("lang,text,expected", [
    ("en", "a1", "a one"),
    ("en", "www.example.de", "www dot example dot de"),
    ("en", "v2.0", "v two point zero"),
    ("en", "US$ 5 is cheap.", "Five US dollars is cheap."),
    ("en", "Yes. a1 is next.", "Yes. a one is next."),
    ("de", "$1,000,000.00", "Ein Dollar,null Komma null null null.null null"),
    ("en", "COVID-19 is here.", "COVID-nineteen is here."),
])
def test_copied_letters_keep_their_case(lang: str, text: str, expected: str) -> None:
    _check(lang, text, expected)


# ---------------------------------------------------------------- r1-9: ranges
@pytest.mark.parametrize("lang,text,expected", [
    ("de", "1.–3.", "Erste bis dritte."),
    ("de", "1. und 2.", "Erste und zweite."),
    ("de", "1. bzw. 2.", "Erste bzw. zweite."),
    ("de", "am 1. und 2. Mai", "am ersten und zweiten Mai"),
    ("de", "5 und 10 Leute", "Fünf und zehn Leute"),
    ("de", "Er sah 5 und 10 Leute.", "Er sah fünf und zehn Leute."),
    ("en", "3rd–5th May", "The third to fifth of May"),
    ("en", "1-3 May", "The first to third of May"),
    ("en", "the 3rd–5th May", "the third to fifth of May"),
    ("en", "from 1-3 May", "from the first to third of May"),
    ("en", "1990s–2000s", "Nineteen nineties to two thousands"),
    ("en", "the '80s–'90s", "the eighties to nineties"),
])
def test_range_unification(lang: str, text: str, expected: str) -> None:
    _check(lang, text, expected)


# ---------------------------------------------------------------- r3: hyphen-glued suffix ranges
@pytest.mark.parametrize("lang,text,expected", [
    ("en", "1990s-2000s", "Nineteen nineties to two thousands"),
    ("en", "80s-90s", "Eighties to nineties"),
    ("en", "80s–90s", "Eighties to nineties"),
    ("en", "5kg-10kg", "Five to ten kilograms"),
    ("en", "in the 1990s-2000s", "in the nineteen nineties to two thousands"),
    ("de", "1990er-2000er", "Neunzehnhundertneunziger bis zweitausender"),
    ("de", "1990er–2000er", "Neunzehnhundertneunziger bis zweitausender"),
    # the letter chain stops before ``-digit``: the second number keeps its own span
    ("en", "3-in-1", "Three-in-one"),
    ("en", "a 5-in-1 tool", "a five-in-one tool"),
])
def test_hyphen_glued_suffix_ranges(lang: str, text: str, expected: str) -> None:
    _check(lang, text, expected)


# ---------------------------------------------------------------- r3: exact matching of range words
@pytest.mark.parametrize("lang,text,expected", [
    ("en", "Between 5 and 10 people.", "Between five and ten people."),
    ("en", "between 5 and 10 people", "between five and ten people"),
    ("de", "Zwischen 5 und 10 Grad.", "Zwischen fünf und zehn Grad."),
    ("de", "zwischen 5 und 10 Grad", "zwischen fünf und zehn Grad"),
])
def test_range_words_match_exactly(lang: str, text: str, expected: str) -> None:
    """Joiner, pair and coordinating words are matched case-sensitively (no folding in the RANGE
    pass); the tables carry the capitalised opener for a sentence start."""
    _check(lang, text, expected)
    pairs = [tuple(p) for p in get_language(lang).patterns["range"]["pair_words"]]
    opener = "Between" if lang == "en" else "Zwischen"
    assert (opener, pairs[0][1]) in pairs and (opener.lower(), pairs[0][1]) in pairs


# ---------------------------------------------------------------- r1-13: fraction glyphs are speakable
def test_lone_fraction_glyph_is_not_raw_fallback() -> None:
    _check("en", "½", "One half")
    _check("de", "½", "Einhalb")
    _check("en", "¾ cup", "Three quarters cup")


# ---------------------------------------------------------------- r2-F4: idempotence
@pytest.mark.parametrize("lang,text,expected", [
    ("en", "@3", "At three"),
    ("en", "- - 4", "Four"),
    ("en", "# # 4", "Four"),
    ("en", "&www.l", "And www dot l"),
    ("en", "4 767://", "Four seven six seven colon slash"),
    ("en", "www.1", "www dot one"),
    ("de", "www.1", "www Punkt eins"),
    ("en", "see www.example.com/orders/4721 now", "see www dot example dot com slash orders slash four seven two one now"),
    ("en", "@−5", "At minus five"),
    ("en", "@+1 (555) 123-4567", "At plus one, five five five, one two three, four five six seven"),
    ("en", "USD 20www.example.de", "Twenty US dollars www dot example dot de"),
    ("en", "Tel. 030 123456&www.l", "Tel. Zero three zero, one two three four five six and www dot l"),
    ("en", "1-3 May&www.l", "The first to third of May and www dot l"),
    ("en", "USD 20https://example.com/x", "Twenty US dollars example dot com slash x"),
    ("en", "@½", "At one half"),
    ("de", "44 767://1/2.", "Vierundvierzig sieben sechs sieben Doppelpunkt Schrägstrich Schrägstrich eins Schrägstrich zwei."),
    # r3: ``@`` before a spoken glyph or sign is read on the first pass
    ("en", "@±0", "At plus or minus zero"),
    ("en", "t@−", "t at minus"),
    ("en", "@%3", "At percent three"),
    ("de", "@%3", "At Prozent drei"),
    ("de", "@±0", "At plus minus null"),
    # r3: a list or heading marker alone on its line, a Unicode hyphen as list marker
    ("en", "#\n4", "Four"),
    ("en", "-\n9", "Nine"),
    ("en", "\u2011 6", "Six"),
    ("de", "#\n4", "Vier"),
    # r3: an address feature after a span that ended in a letter
    ("en", "2 pound.4://", "Two pounds dot four colon slash"),
    ("de", "8 Jahr:s://", "Acht Jahre Doppelpunkt s Doppelpunkt Schrägstrich"),
])
def test_idempotence_regressions(lang: str, text: str, expected: str) -> None:
    _check(lang, text, expected)


# ---------------------------------------------------------------- r2-F5a: data completeness
CORE_LEXICON_KEYS = (
    "months", "month_abbr", "weekdays", "ampm", "currencies", "scales", "units",
    "units_attached_only", "units_spaced_only", "symbols", "fraction_glyph_with_whole",
    "connectives", "electronic", "year_left", "year_right", "non_year_left", "non_year_right",
    "digits_triggers_left", "telephone_triggers", "identifier_stoplist", "abbrev_guard",
    "sentence_starters", "coordinators", "telephone_country_code",
)
CORE_PATTERN_KEYS = ("number", "year", "date", "time", "money", "ordinal", "enumerator_min_lines",
                     "telephone", "identifier", "version", "range", "electronic")


@pytest.mark.parametrize("lang", available_languages())
def test_every_core_key_is_present(lang: str) -> None:
    lexicon = json.loads((DATA / lang / "lexicon.json").read_text(encoding="utf-8"))
    patterns = json.loads((DATA / lang / "patterns.json").read_text(encoding="utf-8"))
    for key in CORE_LEXICON_KEYS:
        assert key in lexicon, (lang, key)
    for key in CORE_PATTERN_KEYS:
        assert key in patterns, (lang, key)
    assert "host_prefixes" in patterns["electronic"]
    assert "dotted" in lexicon["connectives"]
    assert lexicon["telephone_country_code"] in ("digits", "cardinal")


@pytest.mark.parametrize("text,expected", [
    ("2½ Stunden", "Zweieinhalb Stunden"),
    ("etwa 2½ Stunden", "etwa zweieinhalb Stunden"),
    ("2¼ Stunden", "Zweieinviertel Stunden"),
    ("3¾ Meter", "Dreidreiviertel Meter"),
    ("1¾ Stunden", "Eindreiviertel Stunden"),
    ("1¼ Liter", "Eineinviertel Liter"),
    ("Nimm ¼ Liter.", "Nimm ein Viertel Liter."),
])
def test_german_fraction_with_whole(text: str, expected: str) -> None:
    """``fraction_glyph_with_whole`` carries the glued tail (``einviertel``); a lone glyph keeps
    the spaced ``symbols`` form (``ein Viertel``)."""
    _check("de", text, expected)


# ---------------------------------------------------------------- r3: unit after a fraction glyph
@pytest.mark.parametrize("lang,text,expected", [
    ("de", "2½ km", "Zweieinhalb Kilometer"),
    ("de", "½ km", "Einhalb Kilometer"),
    ("de", "2½h", "Zweieinhalb Stunden"),
    ("de", "2½ Std. Dann kam er.", "Zweieinhalb Stunden. Dann kam er."),
    ("en", "2½ km", "Two and a half kilometers"),
    ("en", "½ km", "One half kilometers"),
    ("en", "2½h", "Two and a half hours"),
    ("en", "Add 2½ cups.", "Add two and a half cups."),
    ("en", "¾ cup", "Three quarters cup"),
])
def test_unit_after_fraction_glyph(lang: str, text: str, expected: str) -> None:
    """A unit after a glyph fraction is expanded; the value is never exactly 1, so the unit takes
    its plural form in both languages (the EN measure rule: value != 1 -> plural)."""
    _check(lang, text, expected)


# ---------------------------------------------------------------- r1-M1: left words via the precomputed chain
@pytest.mark.parametrize("lang", available_languages())
def test_left_context_matches_reference_walk(lang: str) -> None:
    from test_goldens import load_vectors
    from linnet_tts_torch.textnorm.scanner import left_words

    finder = SpanFinder(get_language(lang))
    for row in load_vectors(lang):
        sanitized = sanitize(row["input"])
        if sanitized.raw_fallback:
            continue
        tokens = tokenize(sanitized.text)
        for span in finder.find(sanitized.text, tokens, sanitized.line_starts):
            assert span.ctx.left == left_words(tokens, span.start), (row["id"], span.start)


# ---------------------------------------------------------------- r1-10: re-entrancy
def test_span_finder_is_reentrant() -> None:
    norm = Normalizer("en")
    texts = ["5 - 3 = 2", "Born on 3 Jan.", "It is 4:30 pm.", "1990s–2000s", "$5 - 3", "www.example.com/4"] * 20
    expected = [norm.normalize(t) for t in texts]
    results: list[list[str]] = [[] for _ in range(4)]

    def work(slot: int) -> None:
        results[slot] = [norm.normalize(t) for t in texts]

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for got in results:
        assert got == expected


# ---------------------------------------------------------------- r1-11: two-digit years are data
def test_two_digit_year_flag_is_read_by_both_languages() -> None:
    assert get_language("en").patterns["year"]["two_digit_year"] == "expand"
    assert get_language("de").patterns["year"]["two_digit_year"] == "cardinal"
    _check("en", "on 5/6/24", "on May sixth, twenty twenty four")
    _check("de", "am 5.6.24", "am fünften Juni vierundzwanzig")

# ---------------------------------------------------------------- r4 (Rust port): digit runs beyond 128 bits
LONG_DIGIT_RUNS = [
    ("de", "1234567890123456789012345678901234567890 km",
     "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Kilometer"),
    ("de", "1234567890123456789012345678901234567890 €",
     "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Euro"),
    ("de", "1234567890123456789012345678901234567890 %",
     "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Prozent"),
    ("de", "1234567890123456789012345678901234567890,50 €",
     "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Euro fünfzig"),
    ("de", "1234567890123456789012345678901234567890 Mio.",
     "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzig Millionen."),
    ("de", "1234567890123456789012345678901234567890er",
     "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunziger"),
    ("de", "1234567890123456789012345678901234567890prozentig",
     "Sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzigprozentig"),
    ("de", "am 1234567890123456789012345678901234567890. Mai",
     "am sechshundertachtundsiebzig Billionen neunhundertein Milliarden zweihundertvierunddreißig Millionen fünfhundertsiebenundsechzigtausendachthundertneunzigsten Mai"),
    ("de", "999999999999999999999999999999999999999 km",
     "Neunhundertneunundneunzig Billionen neunhundertneunundneunzig Milliarden neunhundertneunundneunzig Millionen neunhundertneunundneunzigtausendneunhundertneunundneunzig Kilometer"),
    ("de", "999999999999999999999999999999999999999 €",
     "Neunhundertneunundneunzig Billionen neunhundertneunundneunzig Milliarden neunhundertneunundneunzig Millionen neunhundertneunundneunzigtausendneunhundertneunundneunzig Euro"),
    ("de", "999999999999999999999999999999999999999 %",
     "Neunhundertneunundneunzig Billionen neunhundertneunundneunzig Milliarden neunhundertneunundneunzig Millionen neunhundertneunundneunzigtausendneunhundertneunundneunzig Prozent"),
    ("en", "1234567890123456789012345678901234567890 km",
     "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero kilometers"),
    ("en", "$1234567890123456789012345678901234567890.50",
     "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero dollars and fifty cents"),
    ("en", "1234567890123456789012345678901234567890%",
     "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero percent"),
    ("en", "1234567890123456789012345678901234567890th",
     "One two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four five six seven eight nine zeroth"),
    ("en", "999999999999999999999999999999999999999 km",
     "Nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine nine kilometers"),
]


@pytest.mark.parametrize("lang,text,expected", LONG_DIGIT_RUNS)
def test_long_digit_runs_spell_like_the_reference(lang: str, text: str, expected: str) -> None:
    """A German cardinal of any length is spelled from its digits: the groups above the largest
    scale word fall away (``(n // 10**exp) % 1000``) and the rest is read as usual, so a 40-digit
    amount reads like its last fifteen digits. The Rust port once saturated at 128 bits here;
    both implementations are pinned to this output. English reads such runs digit by digit."""
    _check(lang, text, expected)

"""Language interface of the text normalizer.

A language contributes exactly three things (see the package README):

* **tables** - ``data/<code>/patterns.json`` (scanner parameters) and ``data/<code>/lexicon.json``
  (word lists); their schema is documented in ``data/schema.md``;
* a :class:`Verbalizer` - code that turns typed records into words;
* :class:`LangHooks` - a fixed set of context decisions the scanner cannot express as data.

The core never branches on the language code: every language-specific choice goes through one
of these three channels. :class:`LanguageModule` bundles them.

All verbalizer methods receive the record and a :class:`SpanContext` and return the words for
the span **without** any surrounding punctuation or spaces; the core splices them back. The
returned text must contain no ASCII digits and must be a fixed point of the normalizer (feeding
it back changes nothing).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..classes import (
    CASE_NONE,
    Cardinal,
    Date,
    Decimal,
    Digits,
    Electronic,
    FractionGlyph,
    Identifier,
    Measure,
    Money,
    Num,
    NumberChain,
    Ordinal,
    Percent,
    Range,
    Score,
    Suffix,
    Suffixed,
    Symbol,
    Telephone,
    Time,
    Version,
    Year,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class SpanContext:
    """What a verbalizer or hook may look at around a span.

    ``left``        up to two words before the span, nearest first, taken from a window of
                    ``scanner.LEFT_WINDOW`` tokens. A word is a run of letters with an attached
                    trailing ``.`` when present (``"Nr."``, ``"der"``), or a stand-alone symbol
                    token (``"#"``). Separators (``, ; :`` quotes, brackets, dashes) and digit
                    runs are skipped.
    ``right``       the first ``scanner.RIGHT_WORDS`` (three) whitespace-delimited chunks of
                    the sanitized text after the span on the same input line, leading spaces
                    removed; ``""`` at the end of the input or line. Hooks need at most two
                    chunks (``n. Chr.``) plus the start of the next one.
    ``range_end``   True while the right end of a ``Range`` is rendered (the left context then
                    belongs to the whole range, not to this end).
    ``line_start``  True when the span begins a line of the original input.
    ``n_enum_lines`` number of input lines that begin with ``<digits>.``.
    """

    left: tuple[str, ...] = ()
    right: str = ""
    line_start: bool = False
    n_enum_lines: int = 0
    range_end: bool = False

    def left_word(self, index: int = 0) -> str:
        return self.left[index] if index < len(self.left) else ""


@dataclass(frozen=True)
class DotContext:
    """Context for ``LangHooks.dot_after_number``: ``line_start`` is True when the number is the
    first token of an input line; ``n_enum_lines`` counts input lines starting with ``<digits>.``;
    ``enumerator_min_lines`` is the language's threshold from ``patterns.json``."""

    line_start: bool
    n_enum_lines: int
    enumerator_min_lines: int


class Verbalizer(ABC):
    """Renders typed records into words. One subclass per language.

    Methods marked *abstract* must be implemented; the others have language-neutral defaults
    that may be overridden. Every method returns the span text only (no leading/trailing
    spaces, no punctuation that was outside the span).
    """

    def __init__(self, patterns: dict, lexicon: dict):
        self.patterns = patterns
        self.lexicon = lexicon

    # -- numbers -----------------------------------------------------------------------------
    @abstractmethod
    def cardinal(self, rec: Cardinal, ctx: SpanContext) -> str:
        """``Cardinal{value: Num, one_form, forced}`` -> words. Must honour ``value.sign``,
        ``value.grouped`` is informational, ``value.scale_exp`` (``3 Mio.`` -> ``drei Millionen``)
        and ``one_form`` (the ``LangHooks.one_form`` answer for an exact 1)."""

    @abstractmethod
    def ordinal(self, rec: Ordinal, ctx: SpanContext) -> str:
        """``Ordinal{value, case, date_day, suffix}`` -> words (``1st`` -> ``first``,
        ``2.`` + case dat -> ``zweiten``). ``date_day`` selects the day-of-date ending column."""

    @abstractmethod
    def decimal(self, rec: Decimal, ctx: SpanContext) -> str:
        """``Decimal{value}`` with ``value.frac`` set -> words (``3.14`` -> ``three point one
        four``). ``value.digits == ""`` means a leading separator (``.5``)."""

    @abstractmethod
    def year(self, rec: Year, ctx: SpanContext) -> str:
        """``Year{value}`` -> the language's year reading (``1999`` -> ``nineteen ninety nine``)."""

    @abstractmethod
    def digits(self, rec: Digits, ctx: SpanContext) -> str:
        """``Digits{digits}`` -> one word per digit (``007`` -> ``zero zero seven``)."""

    # -- numbers with a unit of some kind ----------------------------------------------------
    @abstractmethod
    def percent(self, rec: Percent, ctx: SpanContext) -> str:
        """``Percent{value, marker}`` -> ``five percent`` / ``fuenf Promille``."""

    @abstractmethod
    def money(self, rec: Money, ctx: SpanContext) -> str:
        """``Money{value, currency, position, marker, minor_only, case}`` -> words. ``currency``
        is a key of ``lexicon["currencies"]``; its ``forms`` object is language-defined."""

    @abstractmethod
    def measure(self, rec: Measure, ctx: SpanContext) -> str:
        """``Measure{value, unit, glue, case}`` -> words. ``unit`` is a key of ``lexicon["units"]``
        whose value is ``[one, many]``. ``glue == "-"`` is the attributive form (``5-km run``)."""

    # -- dates and times ---------------------------------------------------------------------
    @abstractmethod
    def date(self, rec: Date, ctx: SpanContext) -> str:
        """``Date{day, month, year, form, case, month_text, day_suffix}`` -> words. Numeric
        two-digit years follow ``patterns["year"]["two_digit_year"]``."""

    @abstractmethod
    def time(self, rec: Time, ctx: SpanContext) -> str:
        """``Time{hour, minute, second, ampm, duration, suffix_consumed, suffix_text}`` -> words.
        A consumed suffix (``Uhr``, ``a.m.``) is re-emitted by the verbalizer, never by the core."""

    def score(self, rec: Score, ctx: SpanContext) -> str:
        """``Score{left, right}`` (``2:1``) -> ``two to one``. Default: cardinals joined by
        ``lexicon["connectives"]["score"]``."""
        joiner = self._connective("score")
        left = self.cardinal(Cardinal(_num(rec.left)), ctx)
        right = self.cardinal(Cardinal(_num(rec.right)), ctx)
        return f"{left} {joiner} {right}"

    # -- codes -------------------------------------------------------------------------------
    def telephone(self, rec: Telephone, ctx: SpanContext) -> str:
        """``Telephone{groups, country_code, separators}``. Default: every group digit by
        digit, groups separated by ``", "``; a country code becomes ``connectives["plus"]`` +
        :meth:`country_code`."""
        groups = [self.digits(Digits(g), ctx) for g in rec.groups]
        if rec.country_code:
            groups.insert(0, f"{self._connective('plus')} {self.country_code(rec.country_code, ctx)}".strip())
        return ", ".join(groups)

    def country_code(self, digits: str, ctx: SpanContext) -> str:
        """Reading of the digits after ``+`` in a telephone number. Default follows
        ``lexicon["telephone_country_code"]``: ``"cardinal"`` (``plus neunundvierzig``) or
        ``"digits"`` (``plus four nine``, the default)."""
        if self.lexicon.get("telephone_country_code", "digits") == "cardinal":
            return self.cardinal(Cardinal(Num(digits)), ctx)
        return self.digits(Digits(digits), ctx)

    def version(self, rec: Version, ctx: SpanContext) -> str:
        """``Version{components, prefix}``. Default: components (see :meth:`digit_block`) joined
        by ``connectives["dotted"]`` (``8.4.9`` -> ``eight point four point nine``), the prefix
        letters copied in front (``v2`` -> ``v two``)."""
        body = f" {self._connective('dotted')} ".join(self.digit_block(c, ctx) for c in rec.components)
        return f"{rec.prefix} {body}" if rec.prefix else body

    def digit_block(self, block: str, ctx: SpanContext) -> str:
        """A digit block of a version or identifier: a block with a leading zero is read digit
        by digit (``04`` -> ``zero four``), any other as a cardinal."""
        if len(block) > 1 and block[0] == "0":
            return self.digits(Digits(block), ctx)
        return self.cardinal(Cardinal(Num(block)), ctx)

    @abstractmethod
    def identifier(self, rec: Identifier, ctx: SpanContext) -> str:
        """``Identifier{parts}`` -> letters as written, each digit block read per the language
        rule (cardinal / pairs / digit by digit), glue rendered as the language prescribes."""

    @abstractmethod
    def with_suffix(self, rec: Suffixed, ctx: SpanContext) -> str:
        """``Suffixed{value, suffix: Suffix{kind, glue, chain, ...}, apostrophe}`` -> words for
        the decade / plural / percent-form / compound / attached-word kinds."""

    # -- symbols and the rest ----------------------------------------------------------------
    def fraction_glyph(self, rec: FractionGlyph, ctx: SpanContext) -> str:
        """``FractionGlyph{glyph, whole, unit, unit_glue}``: :meth:`fraction_words` followed by
        the unit when one was attached. The value of a glyph fraction is never exactly 1, so the
        unit takes its plural (``many``) form from ``lexicon["units"][unit]`` in every language
        (``2½ km`` -> ``two and a half kilometers``, ``½ km`` -> ``one half kilometers``)."""
        text = self.fraction_words(rec, ctx)
        if rec.unit:
            forms = self.lexicon.get("units", {}).get(rec.unit)
            many = forms[1] if forms else rec.unit
            text = f"{text} {many}".strip()
        return text

    def fraction_words(self, rec: FractionGlyph, ctx: SpanContext) -> str:
        """The fraction itself, unit excluded. Default: ``lexicon["symbols"][glyph]``; with a
        whole part, the cardinal of ``whole`` + ``lexicon["connectives"]["and"]`` +
        ``lexicon["fraction_glyph_with_whole"][glyph]`` (falling back to the plain glyph word).
        A language that glues the parts (``zweieinhalb``) overrides this method only."""
        word = self.lexicon.get("symbols", {}).get(rec.glyph, "")
        if rec.whole is None:
            return word
        word = self.lexicon.get("fraction_glyph_with_whole", {}).get(rec.glyph, word)
        whole = self.cardinal(Cardinal(rec.whole), ctx)
        joiner = self._connective("and")
        return f"{whole} {joiner} {word}".strip()

    def symbol(self, rec: Symbol, ctx: SpanContext) -> str:
        """``Symbol{glyph, context}``. Default lookup in ``lexicon["symbols"]``: first
        ``"<glyph>_<context>"``, then ``"<glyph>"``; ``""`` (silent) when neither exists."""
        table = self.lexicon.get("symbols", {})
        if rec.context:
            word = table.get(f"{rec.glyph}_{rec.context}")
            if word is not None:
                return word
        return table.get(rec.glyph, "")

    def electronic(self, rec: Electronic, ctx: SpanContext) -> str:
        """``Electronic{parts, text}``. Default: words as written, digit runs digit by digit,
        punctuation through ``lexicon["electronic"]`` (unknown punctuation is dropped)."""
        table = self.lexicon.get("electronic", {})
        words: list[str] = []
        for part in rec.parts:
            if part.kind == "word":
                words.append(part.text)
            elif part.kind == "digits":
                words.append(self.digits(Digits(part.text), ctx))
            else:
                word = table.get(part.text, "")
                if word:
                    words.append(word)
        return " ".join(w for w in words if w)

    def number_chain(self, rec: NumberChain, ctx: SpanContext) -> str:
        """``NumberChain{numbers}`` (``4-2-3-1``). Default: cardinals separated by a space."""
        return " ".join(self.cardinal(Cardinal(_num(n)), ctx) for n in rec.numbers)

    @abstractmethod
    def range_join(self, left: str, right: str, rec: Range, ctx: SpanContext) -> str:
        """Join the already rendered ends of a ``Range``. ``rec.joiner`` is ``"dash"`` or
        ``"word"`` (``rec.joiner_text`` as written); ``rec.opener`` is the pair word before the
        left end (``between``) when present. Returns e.g. ``"five to ten percent"``."""

    # -- helpers -----------------------------------------------------------------------------
    def _connective(self, key: str) -> str:
        return self.lexicon.get("connectives", {}).get(key, "")

    def sign_prefix(self, sign: str) -> str:
        """``"-"`` -> ``connectives["minus"] + " "``, ``"+"`` -> ``connectives["plus"] + " "``,
        ``""`` -> ``""``. Shared by every number rendering."""
        if sign == "-":
            return self._connective("minus") + " "
        if sign == "+":
            return self._connective("plus") + " "
        return ""


def _num(digits: str) -> Num:
    return Num(digits=digits)


class LangHooks(ABC):
    """Context decisions the scanner delegates to the language. Fixed set; no other hook exists.

    ``left``/``right`` follow the :class:`SpanContext` conventions: ``left`` is up to two words
    before the number (nearest first, attached trailing ``.`` kept), ``right`` is the first few
    words after the span with leading spaces removed (``""`` at the end of the input or line).
    """

    def __init__(self, patterns: dict, lexicon: dict):
        self.patterns = patterns
        self.lexicon = lexicon

    @abstractmethod
    def dot_after_number(self, left: tuple[str, ...], right: str, ctx: DotContext) -> str:
        """Called for ``<digits>.`` when the dot was not consumed by an earlier class and the
        text after the dot does not start with a digit. Returns ``DOT_ORDINAL`` (the dot is an
        ordinal marker and belongs to the span), ``DOT_SENTENCE_END`` (the dot stays outside the
        span) or ``DOT_ENUMERATOR`` (the number starts a list item; the dot stays, the number is
        read as a cardinal)."""

    @abstractmethod
    def sentence_start(self, right: str) -> bool:
        """True when ``right`` begins a new sentence. Used by the core for the consumed-dot rule:
        a dot swallowed by a span (``a.m.``, ``15.12.``, ``5 Std.``) is restored iff the span
        ends the input or ``sentence_start(right)`` is True."""

    @abstractmethod
    def year_context(self, left: tuple[str, ...], right: str) -> bool:
        """Positive year signals only (``in``, ``since``, month names, ``AD``...). Called for a
        bare number inside ``patterns["year"]["context_window"]`` but outside ``bare_window``,
        after the core has already ruled out the negative signals (``non_year_left/right``)."""

    @abstractmethod
    def attached_suffix(self, number: str, glue: str, chain: str) -> Suffix:
        """Classify a chain of letters glued to a number: ``number`` is the number as written
        (``"1990"``, ``"'90"``, ``"5"``), ``glue`` is ``""``, ``"-"`` or ``"%"``, ``chain`` is the
        whole hyphen-joined tail (``"s"``, ``"year-old"``, ``"kg-Sack"``, ``"ige"``, ``"K"``).
        Return ``Suffix(kind=SUFFIX_NONE)`` when the chain is an unrelated word."""

    def case_hint(self, left: tuple[str, ...], cls: str) -> str:
        """Grammatical case implied by the words before a number (``CASE_DAT``, ``CASE_NOM``,
        ``CASE_EIN`` or ``CASE_NONE``) for a record of class ``cls`` (``CLS_ORDINAL``,
        ``CLS_DATE``, ``CLS_MEASURE`` or ``CLS_MONEY``; a measure may follow other rules than an
        ordinal, e.g. the dative of ``vor 1 Jahr``). Default: ``CASE_NONE``."""
        return CASE_NONE

    @abstractmethod
    def one_form(self, right: str) -> str:
        """Word for an exact ``1`` read as a cardinal, given the text after it (``"one"``;
        ``"ein"``/``"eins"`` depending on what follows)."""

    @abstractmethod
    def abbrev_guard(self, token: str, left: tuple[str, ...], right: str) -> str:
        """``token`` is a word with its attached dot (``"Dr."``, ``"No."``, ``"B."``). Return
        ``GUARD_KEEP_DOT`` when the dot is an abbreviation dot (not a sentence end), otherwise
        ``GUARD_SENTENCE_END``. Two-word abbreviations (``z. B.``) see their first word in
        ``left[0]``."""


@dataclass(frozen=True)
class LanguageModule:
    """Everything the core needs for one language."""

    code: str
    patterns: dict
    lexicon: dict
    hooks: LangHooks
    verbalizer: Verbalizer


def load_tables(code: str) -> tuple[dict, dict]:
    """Read ``data/<code>/patterns.json`` and ``data/<code>/lexicon.json``."""
    folder = DATA_DIR / code
    with open(folder / "patterns.json", encoding="utf-8") as fh:
        patterns = json.load(fh)
    with open(folder / "lexicon.json", encoding="utf-8") as fh:
        lexicon = json.load(fh)
    return patterns, lexicon


__all__ = [
    "DATA_DIR", "DotContext", "LangHooks", "LanguageModule", "SpanContext", "Verbalizer",
    "load_tables",
]

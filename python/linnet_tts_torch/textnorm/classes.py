"""Typed records produced by the scanner and consumed by a language's Verbalizer.

Every record is a plain dataclass with string/int/bool fields so that the runtime port can mirror
them field by field. Numbers are kept as digit strings (never converted to int by the core):
leading zeros, trailing decimal zeros and the exact grouping of the input must survive to the
verbalizer. All numeric strings contain ASCII digits only.

Class names follow the taxonomy of the design document; the order of detection lives in
``scanner.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------- shared value types


@dataclass(frozen=True)
class Num:
    """A number as written: integer digits, optional fraction digits, sign and scale.

    ``digits``     integer part without separators (``"1234"``); ``""`` for a leading-separator
                   decimal such as ``.5``.
    ``frac``       fraction digits after the decimal separator, ``None`` when absent. ``"50"`` for
                   ``2.50`` (trailing zeros are preserved).
    ``sign``       ``""``, ``"-"`` or ``"+"`` (U+2212 is normalized to ``"-"``).
    ``grouped``    True when the integer part was written with group separators (``1,234``).
    ``scale_exp``  power of ten of an attached scale word/abbreviation (``$5k`` -> 3,
                   ``3 Mio.`` -> 6), ``None`` when none.
    ``scale_text`` the scale surface form as written (``"k"``, ``"Mio."``, ``"million"``).
    """

    digits: str
    frac: str | None = None
    sign: str = ""
    grouped: bool = False
    scale_exp: int | None = None
    scale_text: str = ""

    def is_one(self) -> bool:
        """Exactly the integer 1 (``"1"``, no fraction, no sign, no scale)."""
        return self.digits == "1" and self.frac is None and self.sign == "" and self.scale_exp is None


@dataclass(frozen=True)
class Suffix:
    """Result of ``LangHooks.attached_suffix``: what a letter chain glued to a number means.

    ``kind``      one of the ``SUFFIX_*`` constants below.
    ``glue``      ``""`` (directly attached), ``"-"`` (hyphen) or ``"%"`` (after a percent sign).
    ``chain``     the whole chain after the glue, hyphens included (``"year-old"``, ``"kg-Sack"``,
                  ``"ige"``, ``"s"``).
    ``ending``    optional grammatical ending extracted by the hook (``"e"`` in ``50%ige``).
    ``unit``      for ``SUFFIX_UNIT``: the lexicon ``units`` key.
    ``scale_exp`` for ``SUFFIX_SCALE``: the power of ten.
    ``elements``  for ``SUFFIX_COMPOUND``: the hyphen-separated elements of the chain.
    """

    kind: str
    glue: str = ""
    chain: str = ""
    ending: str = ""
    unit: str = ""
    scale_exp: int | None = None
    elements: tuple[str, ...] = ()


SUFFIX_DECADE = "decade"          # 1990s, '90s, 1990er, 1990ern
SUFFIX_PLURAL = "plural"          # 30s, 100s, 5s
SUFFIX_ORDINAL = "ordinal"        # 1st (when a language reports it through the hook)
SUFFIX_PERCENT = "percent"        # 50%ige, 5-prozentig
SUFFIX_UNIT = "unit"              # 10km, 5-km
SUFFIX_SCALE = "scale"            # 5k, 3Mio.
SUFFIX_IDENTIFIER = "identifier"  # 4K, 5G, 320i
SUFFIX_COMPOUND = "compound"      # 5-kg-Sack, 3-Zimmer-Wohnung
SUFFIX_WORD = "word"              # 5-year-old, 2x, 3-fach, 10-Jaehrige
SUFFIX_NONE = "none"              # the chain is not a suffix; leave it outside the span

# Grammatical case hints returned by ``LangHooks.case_hint``.
CASE_NONE = "none"
CASE_NOM = "nom"
CASE_DAT = "dat"
CASE_EIN = "ein"

# Record classes a ``LangHooks.case_hint`` question is asked for (its ``cls`` argument).
CLS_ORDINAL = "ordinal"
CLS_DATE = "date"
CLS_MEASURE = "measure"
CLS_MONEY = "money"


# Results of ``LangHooks.dot_after_number``.
DOT_ORDINAL = "ordinal"
DOT_SENTENCE_END = "sentence_end"
DOT_ENUMERATOR = "enumerator"

# Results of ``LangHooks.abbrev_guard``.
GUARD_KEEP_DOT = "keep_dot"
GUARD_SENTENCE_END = "sentence_end"

# Normalized meridiem values of ``Time.ampm`` (the values of ``lexicon["ampm"]``).
AMPM_AM = "am"
AMPM_PM = "pm"
AMPM_VALUES = frozenset((AMPM_AM, AMPM_PM))

# ---------------------------------------------------------------- span records


@dataclass(frozen=True)
class Cardinal:
    value: Num
    one_form: str = ""       # ``LangHooks.one_form`` result when ``value.is_one()``, else ""
    forced: bool = False     # True when a year reading was ruled out by an explicit signal


@dataclass(frozen=True)
class Ordinal:
    value: Num
    case: str = CASE_NONE
    date_day: bool = False   # True when the ordinal is the day of a date (set by the RANGE pass)
    suffix: str = ""         # written suffix (``"st"``), ``"."`` for a dot marker


@dataclass(frozen=True)
class Decimal:
    value: Num


@dataclass(frozen=True)
class FractionGlyph:
    """``glyph`` is one of the FRACTION_GLYPHS; ``whole`` is the ``2`` of ``2½`` (None for a lone
    glyph). ``unit`` is a ``lexicon["units"]`` key when a unit follows the glyph (``2½ km``,
    ``½ cup`` is not: ``cup`` is a plain word), ``""`` otherwise; ``unit_glue`` is ``""`` for an
    attached unit and ``" "`` for a spaced one."""

    glyph: str
    whole: Num | None = None
    unit: str = ""
    unit_glue: str = " "


@dataclass(frozen=True)
class Percent:
    value: Num
    marker: str              # ``"%"`` or the per-mille sign


@dataclass(frozen=True)
class Money:
    value: Num
    currency: str            # key of ``lexicon["currencies"]``
    position: str            # ``"prefix"`` (symbol before the number) or ``"suffix"``
    marker: str              # the currency surface as written (``"$"``, ``"EUR"``, ``"euros"``)
    minor_only: bool = False  # the amount is in the minor unit (``50 cents``)
    case: str = CASE_NONE


@dataclass(frozen=True)
class Measure:
    value: Num
    unit: str                # key of ``lexicon["units"]``
    glue: str = " "          # ``""`` attached, ``" "`` spaced, ``"-"`` attributive hyphen
    case: str = CASE_NONE


@dataclass(frozen=True)
class Date:
    """``form``: ``month_day`` (May 12), ``day_month`` (24 June, 3. Maerz), ``day_of_month``
    (4th of July) or ``numeric`` (05/12/2015, 3.3.2026, 2015-05-12, 15.12.).

    ``day``/``year`` are digit strings as written (``"03"``, ``"26"``); ``month`` is 1..12.
    ``year`` is ``None`` when absent. ``month_text`` is the month as written for text forms
    (``"Sept."``), ``""`` for numeric forms.
    """

    day: str
    month: int
    year: str | None
    form: str
    case: str = CASE_NONE
    month_text: str = ""
    day_suffix: str = ""     # ``"rd"`` in ``3rd March``, ``"."`` for a dot marker, else ""


@dataclass(frozen=True)
class Time:
    """``hour``/``minute``/``second`` are digit strings as written (``"08"``, ``"05"``).

    ``ampm`` is ``AMPM_AM``/``AMPM_PM`` (normalized) or ``""``. ``duration`` is True for ``h:mm:ss``.
    ``suffix_consumed`` is True when the span swallowed a suffix word (``Uhr``) or an am/pm form.
    ``suffix_text`` is that suffix as written.
    """

    hour: str
    minute: str | None = None
    second: str | None = None
    ampm: str = ""
    duration: bool = False
    suffix_consumed: bool = False
    suffix_text: str = ""


@dataclass(frozen=True)
class Score:
    """``N:M`` that is not a valid clock time (2:1, 100:1, 25:30)."""

    left: str
    right: str


@dataclass(frozen=True)
class Year:
    value: Num


@dataclass(frozen=True)
class Telephone:
    groups: tuple[str, ...]   # digit groups as written, country code excluded
    country_code: str = ""    # digits after a leading ``+``, ``""`` when none
    separators: tuple[str, ...] = ()  # separator between group i and i+1 (``" "``, ``"-"``, ...)


@dataclass(frozen=True)
class Digits:
    digits: str


@dataclass(frozen=True)
class Version:
    components: tuple[str, ...]  # digit strings (``("8", "4", "9")``, ``("8", "04")``)
    prefix: str = ""             # ``"v"`` in ``v8.8.1``


@dataclass(frozen=True)
class IdentifierPart:
    kind: str   # ``"letters"``, ``"digits"`` or ``"glue"`` (``" "`` or ``"-"``)
    text: str


@dataclass(frozen=True)
class Identifier:
    """Letters and digits glued together (RTX3080, B2B, COVID-19, RTX 4090, 5G-Netz)."""

    parts: tuple[IdentifierPart, ...]


@dataclass(frozen=True)
class Suffixed:
    """A number with a suffix the language hook classified (decade, plural, percent form,
    hyphen compound, attached word)."""

    value: Num
    suffix: Suffix
    apostrophe: bool = False  # ``'90s``: a leading apostrophe was part of the span


@dataclass(frozen=True)
class NumberChain:
    """Three or more numbers joined by hyphens (``4-2-3-1``): read as cardinals in a row."""

    numbers: tuple[str, ...]


@dataclass(frozen=True)
class Symbol:
    """``glyph`` as written (``"&"``, the multiplication sign, ``"#"``); ``context`` is one of
    ``""``, ``"between_numbers"``, ``"after_number"``, ``"after_letter"``, ``"before_number"``,
    ``"operator"`` (a spaced hyphen inside an arithmetic row)."""

    glyph: str
    context: str = ""


@dataclass(frozen=True)
class ElectronicPart:
    kind: str   # ``"word"``, ``"digits"`` or ``"punct"``
    text: str


@dataclass(frozen=True)
class Electronic:
    parts: tuple[ElectronicPart, ...]
    text: str   # the span as written (scheme already removed)


@dataclass(frozen=True)
class Range:
    """Two adjacent numeric spans joined by a dash or a joiner word.

    ``joiner`` is ``"dash"`` or ``"word"``; ``joiner_text`` is the joiner as written (``"-"``,
    ``"to"``, ``"bis"``). ``opener`` is the pair word found before the left end (``"between"``,
    ``"zwischen"``) or ``""``. The ends are already de-duplicated by the RANGE pass (a unit,
    currency or percent shared by both ends is kept on the right end only).
    """

    left: object
    right: object
    joiner: str
    joiner_text: str
    opener: str = ""


# Glyphs the scanner classifies as FRACTION-glyph (the sanitizer leaves them untouched).
FRACTION_GLYPHS = frozenset("¼½¾⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞")

# Markers the scanner classifies as PERCENT.
PERCENT_MARKERS = frozenset(("%", "‰"))

# Prosodic punctuation: passes through untouched and is never a SYMBOL candidate.
PROSODIC_PUNCT = frozenset(".,;:!?'\"“”„‘’«»()[]{}-–—/\\… ")

# Opening quotes/brackets that are transparent for sentence-start detection.
OPENING_PUNCT = frozenset("\"“‘'„«»([{")

# Closing quotes/brackets that may follow a sentence-final mark.
CLOSING_PUNCT = frozenset("\"”’'“»«)]}")

SENTENCE_FINAL = frozenset(".!?")

# Signs accepted directly before a digit (U+2212 is always a minus).
MINUS_SIGNS = frozenset(("-", "−"))
PLUS_SIGN = "+"

# Dashes that join the two ends of a RANGE.
RANGE_DASHES = frozenset(("-", "–", "—"))

# Operators that make a spaced hyphen an operator instead of a range joiner.
ROW_OPERATORS = frozenset(("+", "-", "−", "=", "×", "/"))
ROW_OPERATOR_TRIGGERS = frozenset(("=", "+"))

# Record classes that carry a grammatical ``case`` field (see ``LangHooks.case_hint``).
CASED_RECORDS = (Ordinal, Money, Measure, Date)

RECORD_TYPES = (
    Cardinal, Ordinal, Decimal, FractionGlyph, Percent, Money, Measure, Date, Time, Score, Year,
    Telephone, Digits, Version, Identifier, Suffixed, NumberChain, Symbol, Electronic, Range,
)

__all__ = [name for name in dir() if not name.startswith("_")]

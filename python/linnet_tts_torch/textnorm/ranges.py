"""Stage 2b: RANGE combinator. A second pass over the typed spans.

Two adjacent numeric spans joined by a dash (attached or spaced) or by a joiner word from
``patterns["range"]`` become one ``Range`` span. The pass also

* de-duplicates a unit / currency / percent sign shared by both ends to the right end,
* scopes a prefix currency symbol on the left end over the whole range (``$5-10``),
* reads both ends of a ``dddd-dddd`` pair as years when one of them is a year,
* turns a bare number next to a date into the day of that date (``March 15-17``,
  ``3.-5. Mai``) and lets the right end inherit the grammatical case of the left end,
* makes the right end of a dot-ordinal pair an ordinal too (``1.-3.``, ``1. und 2.``): the
  dot after the right number joins the span and is restored by the consumed-dot rule. A
  coordinating word from ``lexicon["coordinators"]`` joins only such pairs.

Joiner words, pair words and coordinators are matched exactly (case-sensitive), like every
word list of the language hooks; the tables list a capitalised variant where a sentence may
start with the word (``Between``, ``Zwischen``). See ``data/schema.md``.

A spaced hyphen inside an arithmetic row (``5 - 3 = 2``) was already turned into a minus
``Symbol`` by the scanner, so it never reaches this pass.
"""

from __future__ import annotations

from dataclasses import replace

from .classes import (
    CASE_NONE,
    CASED_RECORDS,
    RANGE_DASHES,
    SUFFIX_DECADE,
    SUFFIX_PLURAL,
    Cardinal,
    Date,
    Decimal,
    Identifier,
    Measure,
    Money,
    Ordinal,
    Percent,
    Range,
    Suffixed,
    Time,
    Year,
)
from .lang.base import LanguageModule, SpanContext
from .scanner import Span
from .tokens import DIGIT, LETTER, PUNCT, SPACE, Token

_RANGEABLE = (Cardinal, Year, Ordinal, Decimal, Percent, Money, Measure, Date, Time, Identifier, Suffixed)

# Suffixed ends that may form a range: decades and plurals (``1990s-2000s``, ``80s-90s``).
_RANGEABLE_SUFFIX_KINDS = frozenset((SUFFIX_DECADE, SUFFIX_PLURAL))


def _rangeable_left(rec: object) -> bool:
    if isinstance(rec, Identifier):
        return bool(rec.parts) and rec.parts[-1].kind == "digits"
    if isinstance(rec, Date):
        return rec.year is None
    if isinstance(rec, Suffixed):
        return rec.suffix.kind in _RANGEABLE_SUFFIX_KINDS
    return isinstance(rec, _RANGEABLE)


def _rangeable_right(rec: object) -> bool:
    if isinstance(rec, Identifier):
        return False
    if isinstance(rec, Suffixed):
        return rec.suffix.kind in _RANGEABLE_SUFFIX_KINDS
    return isinstance(rec, _RANGEABLE)


def _bare(rec: object) -> object:
    """The plain number of a Measure / Money / Percent end."""
    value = rec.value  # type: ignore[attr-defined]
    return Decimal(value) if value.frac is not None else Cardinal(value)


def _is_bare_four_digit(rec: object) -> bool:
    if isinstance(rec, Year):
        return True
    if isinstance(rec, Cardinal):
        v = rec.value
        return v.frac is None and not v.grouped and not v.sign and len(v.digits) == 4 and not rec.forced
    return False


def _case_of(rec: object) -> str:
    if isinstance(rec, CASED_RECORDS):
        return rec.case
    return CASE_NONE


def _with_case(rec: object, case: str) -> object:
    if isinstance(rec, CASED_RECORDS) and rec.case == CASE_NONE and case != CASE_NONE:
        return replace(rec, case=case)
    return rec


def _is_plain_cardinal(rec: object) -> bool:
    return isinstance(rec, Cardinal) and rec.value.frac is None and not rec.value.sign


def _dot_ordinal_pair(left: object, right: object, tokens: list[Token], b: Span) -> bool:
    """``1.-3.`` / ``1. und 2.``: the left end is a dot ordinal, the right end a plain cardinal
    directly followed by a dot that no digit continues."""
    if not (isinstance(left, Ordinal) and left.suffix == "." and _is_plain_cardinal(right)):
        return False
    if b.end >= len(tokens) or tokens[b.end].kind != PUNCT or tokens[b.end].text != ".":
        return False
    return b.end + 1 >= len(tokens) or tokens[b.end + 1].kind != DIGIT


def combine_ranges(tokens: list[Token], spans: list[Span], lang: LanguageModule) -> list[Span]:
    """Merge adjacent spans joined by a dash or a joiner word into ``Range`` spans.

    ``tokens`` are the tokens of the sanitized text, ``spans`` the scanner output in order.
    Returns a new span list of the same kind in which every merged pair is one span whose
    record is a :class:`Range` (ends already unified, see the module docstring)."""
    range_cfg = lang.patterns.get("range", {})
    joiner_words = frozenset(range_cfg.get("joiner_words", ()))
    pair_words = [(a, b) for a, b in range_cfg.get("pair_words", ())]
    openers = frozenset(a for a, _ in pair_words)
    # joiner word -> the openers it closes (several pairs may share a joiner: ``between``/``Between``)
    closers: dict[str, frozenset[str]] = {}
    for a, b in pair_words:
        closers[b] = closers.get(b, frozenset()) | {a}
    coordinators = frozenset(lang.lexicon.get("coordinators", ()))

    out: list[Span] = []
    i = 0
    while i < len(spans):
        a = spans[i]
        if i + 1 < len(spans):
            b = spans[i + 1]
            joined = _joiner_between(tokens, a, b, joiner_words, closers, coordinators)
            if joined is not None and _rangeable_left(a.record) and _rangeable_right(b.record):
                joiner, joiner_text = joined
                opener = _opener_before(tokens, a, openers)
                dot_pair = _dot_ordinal_pair(a.record, b.record, tokens, b)
                accept = True
                if joiner == "coord":
                    # a coordinating word joins dot-ordinal pairs only
                    accept = dot_pair
                    joiner = "word"
                elif joiner == "word" and joiner_text in closers and opener not in closers[joiner_text]:
                    accept = joiner_text in coordinators and dot_pair
                if accept:
                    left, right = _unify(a.record, b.record)
                    end = b.end
                    consumed_dot = b.consumed_dot
                    if dot_pair:
                        right = Ordinal(right.value, case=_case_of(left), suffix=".")  # type: ignore[attr-defined]
                        end = b.end + 1
                        consumed_dot = True
                    rec = Range(left, right, joiner, joiner_text, opener)
                    ctx = SpanContext(left=a.ctx.left, right=b.ctx.right, line_start=a.ctx.line_start, n_enum_lines=a.ctx.n_enum_lines)
                    out.append(Span(a.start, end, rec, ctx, consumed_dot=consumed_dot))
                    i += 2
                    continue
        out.append(a)
        i += 1
    return out


def _joiner_between(tokens: list[Token], a: Span, b: Span, joiner_words: frozenset[str],
                    closers: dict[str, frozenset[str]], coordinators: frozenset[str]) -> tuple[str, str] | None:
    """The joiner between two spans: ``("dash", text)``, ``("word", text)`` for a joiner or pair
    word, ``("coord", text)`` for a coordinating word (``und``, ``bzw.``), else None."""
    between = tokens[a.end:b.start]
    if len(between) == 1 and between[0].kind == PUNCT and between[0].text in RANGE_DASHES:
        return "dash", between[0].text
    if len(between) >= 3 and between[0].kind == SPACE and between[-1].kind == SPACE:
        inner = between[1:-1]
        if len(inner) == 1:
            mid = inner[0]
            if mid.kind == PUNCT and mid.text in RANGE_DASHES:
                return "dash", mid.text
            if mid.kind == LETTER:
                word = mid.text
                if word in joiner_words or word in closers:
                    return "word", word
                if word in coordinators:
                    return "coord", word
        elif len(inner) == 2 and inner[0].kind == LETTER and inner[1].kind == PUNCT and inner[1].text == ".":
            word = inner[0].text + "."
            if word in coordinators:
                return "coord", word
    return None


def _opener_before(tokens: list[Token], a: Span, openers: frozenset[str]) -> str:
    k = a.start - 1
    while k >= 0 and tokens[k].kind == SPACE:
        k -= 1
    if k >= 0 and tokens[k].kind == LETTER and tokens[k].text in openers:
        return tokens[k].text
    return ""


def _unify(left: object, right: object) -> tuple[object, object]:
    # shared unit / percent / currency -> right end only
    if isinstance(left, Measure) and isinstance(right, Measure) and left.unit == right.unit:
        left = _bare(left)
    elif isinstance(left, Percent) and isinstance(right, Percent) and left.marker == right.marker:
        left = _bare(left)
    elif isinstance(left, Money) and isinstance(right, Money) and left.currency == right.currency \
            and left.value.frac is None and right.value.frac is None and left.minor_only == right.minor_only:
        left = _bare(left)
    elif isinstance(left, Money) and left.position == "prefix" and left.value.frac is None \
            and isinstance(right, (Cardinal, Year)) and right.value.frac is None and not right.value.sign:
        right = Money(value=right.value, currency=left.currency, position=left.position, marker=left.marker, minor_only=left.minor_only, case=left.case)
        left = _bare(left)
    # dddd-dddd: one class for both ends
    if _is_bare_four_digit(left) and _is_bare_four_digit(right) and (isinstance(left, Year) or isinstance(right, Year)):
        if isinstance(left, Cardinal):
            left = Year(left.value)
        if isinstance(right, Cardinal):
            right = Year(right.value)
    # a date on one side makes a bare number on the other side a day ordinal
    if isinstance(left, Date) and _is_plain_cardinal(right):
        right = Ordinal(right.value, case=left.case, date_day=True)  # type: ignore[union-attr]
    elif isinstance(right, Date):
        if _is_plain_cardinal(left):
            left = Ordinal(left.value, case=right.case if _case_of(left) == CASE_NONE else _case_of(left), date_day=True)  # type: ignore[union-attr]
        elif isinstance(left, Ordinal):
            left = replace(left, date_day=True)
    # the right end inherits the case of the left context
    right = _with_case(right, _case_of(left))
    return left, right


__all__ = ["combine_ranges"]

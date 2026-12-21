"""Stage 2b: RANGE combinator. A second pass over the typed spans.

Two adjacent numeric spans joined by a dash (attached or spaced) or by a joiner word from
``patterns["range"]`` become one ``Range`` span. The pass also

* de-duplicates a unit / currency / percent sign shared by both ends to the right end,
* scopes a prefix currency symbol on the left end over the whole range (``$5-10``),
* reads both ends of a ``dddd-dddd`` pair as years when one of them is a year,
* turns a bare number next to a date into the day of that date (``March 15-17``,
  ``3.-5. Mai``) and lets the right end inherit the grammatical case of the left end.

A spaced hyphen inside an arithmetic row (``5 - 3 = 2``) was already turned into a minus
``Symbol`` by the scanner, so it never reaches this pass.
"""

from __future__ import annotations

from dataclasses import replace

from .classes import (
    CASE_NONE,
    RANGE_DASHES,
    Cardinal,
    Date,
    Decimal,
    Identifier,
    Measure,
    Money,
    Ordinal,
    Percent,
    Range,
    Time,
    Year,
)
from .lang.base import LanguageModule, SpanContext
from .scanner import Span
from .tokens import LETTER, PUNCT, Token

_RANGEABLE = (Cardinal, Year, Ordinal, Decimal, Percent, Money, Measure, Date, Time, Identifier)


def _rangeable_left(rec: object) -> bool:
    if isinstance(rec, Identifier):
        return bool(rec.parts) and rec.parts[-1].kind == "digits"
    if isinstance(rec, Date):
        return rec.year is None
    return isinstance(rec, _RANGEABLE)


def _rangeable_right(rec: object) -> bool:
    if isinstance(rec, Identifier):
        return False
    if isinstance(rec, Date):
        return rec.year is None or True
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
    return getattr(rec, "case", CASE_NONE)


def _with_case(rec: object, case: str) -> object:
    if hasattr(rec, "case") and getattr(rec, "case") == CASE_NONE and case != CASE_NONE:
        return replace(rec, case=case)  # type: ignore[arg-type]
    return rec


def combine_ranges(tokens: list[Token], spans: list[Span], lang: LanguageModule) -> list[Span]:
    joiner_words = frozenset(w.casefold() for w in lang.patterns.get("range", {}).get("joiner_words", ()))
    pair_words = [(a.casefold(), b.casefold()) for a, b in lang.patterns.get("range", {}).get("pair_words", ())]
    openers = frozenset(a for a, _ in pair_words)
    closers = {b: a for a, b in pair_words}

    out: list[Span] = []
    i = 0
    while i < len(spans):
        a = spans[i]
        if i + 1 < len(spans):
            b = spans[i + 1]
            joined = _joiner_between(tokens, a, b, joiner_words, closers)
            if joined is not None and _rangeable_left(a.record) and _rangeable_right(b.record):
                joiner, joiner_text = joined
                opener = _opener_before(tokens, a, openers)
                if joiner == "word" and joiner_text.casefold() in closers and closers[joiner_text.casefold()] != opener:
                    joined = None
                else:
                    left, right = _unify(a.record, b.record)
                    rec = Range(left, right, joiner, joiner_text, opener)
                    ctx = SpanContext(left=a.ctx.left, right=b.ctx.right, line_start=a.ctx.line_start, n_enum_lines=a.ctx.n_enum_lines)
                    out.append(Span(a.start, b.end, rec, ctx, consumed_dot=b.consumed_dot))
                    i += 2
                    continue
        out.append(a)
        i += 1
    return out


def _joiner_between(tokens: list[Token], a: Span, b: Span, joiner_words: frozenset[str], closers: dict[str, str]) -> tuple[str, str] | None:
    between = tokens[a.end:b.start]
    if len(between) == 1 and between[0].kind == PUNCT and between[0].text in RANGE_DASHES:
        return "dash", between[0].text
    if len(between) == 3 and between[0].kind == "space" and between[2].kind == "space":
        mid = between[1]
        if mid.kind == PUNCT and mid.text in RANGE_DASHES:
            return "dash", mid.text
        if mid.kind == LETTER and (mid.text.casefold() in joiner_words or mid.text.casefold() in closers):
            return "word", mid.text
    return None


def _opener_before(tokens: list[Token], a: Span, openers: frozenset[str]) -> str:
    k = a.start - 1
    while k >= 0 and tokens[k].kind == "space":
        k -= 1
    if k >= 0 and tokens[k].kind == LETTER and tokens[k].text.casefold() in openers:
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
    if isinstance(left, Date) and isinstance(right, Cardinal) and right.value.frac is None and not right.value.sign:
        right = Ordinal(right.value, case=left.case, date_day=True)
    elif isinstance(right, Date):
        if isinstance(left, Cardinal) and left.value.frac is None and not left.value.sign:
            left = Ordinal(left.value, case=right.case if _case_of(left) == CASE_NONE else _case_of(left), date_day=True)
        elif isinstance(left, Ordinal):
            left = replace(left, date_day=True)
    # the right end inherits the case of the left context
    right = _with_case(right, _case_of(left))
    _ = Time
    return left, right


__all__ = ["combine_ranges"]

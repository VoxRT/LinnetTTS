"""``LangHooks`` for English: the context decisions the scanner delegates to the language."""

from __future__ import annotations

from ...classes import (
    CASE_NONE,
    DOT_ENUMERATOR,
    DOT_SENTENCE_END,
    GUARD_KEEP_DOT,
    GUARD_SENTENCE_END,
    SUFFIX_COMPOUND,
    SUFFIX_DECADE,
    SUFFIX_IDENTIFIER,
    SUFFIX_NONE,
    SUFFIX_ORDINAL,
    SUFFIX_PLURAL,
    SUFFIX_UNIT,
    SUFFIX_WORD,
    Suffix,
)
from ...tokens import fold, is_ascii_digit, is_latin_letter, is_upper, is_upper_letter
from ..base import DotContext, LangHooks
from .numbers import NBSP, TRAILING_PUNCT

# First characters of ``right`` that open a new sentence besides a capital letter.
SENTENCE_OPENERS = frozenset("\"“‘'([")


class EnglishHooks(LangHooks):
    def __init__(self, patterns: dict, lexicon: dict):
        super().__init__(patterns, lexicon)
        self.ordinal_suffixes = frozenset(fold(s) for s in patterns.get("ordinal", {}).get("suffixes", ()))
        self.units = dict(lexicon.get("units", {}))
        self.units_spaced_only = frozenset(lexicon.get("units_spaced_only", ()))
        self.stoplist = frozenset(lexicon.get("identifier_stoplist", ()))
        self.one_word: str = lexicon["ones"][1]

        year_left = {fold(w) for w in lexicon.get("year_left", ())}
        # a month name to the left makes a four-digit number a year (``March 3, 1066``)
        for month in lexicon.get("months", ()):
            year_left.add(fold(month))
        for abbr in lexicon.get("month_abbr", {}):
            year_left.add(fold(abbr).rstrip("."))
            year_left.add(fold(abbr).rstrip(".") + ".")
        self.year_left = frozenset(year_left)
        self.year_right = frozenset(w.rstrip(".") for w in lexicon.get("year_right", ()))

        self.abbrev = frozenset(lexicon.get("abbrev_guard", ()))
        self.abbrev_fold = frozenset(fold(w) for w in self.abbrev)
        self.abbrev_before_digit = frozenset(lexicon.get("abbrev_guard_before_digit", ()))
        self.abbrev_before_digit_fold = frozenset(fold(w) for w in self.abbrev_before_digit)

    # -- dots ---------------------------------------------------------------------------------
    def dot_after_number(self, left: tuple[str, ...], right: str, ctx: DotContext) -> str:
        """A dot after a number is never an ordinal marker in English. At the start of an input
        line, followed by a word, it is a list enumerator; otherwise it ends the sentence."""
        if ctx.line_start and ctx.n_enum_lines >= ctx.enumerator_min_lines:
            first = right[:1]
            if first and is_latin_letter(first):
                return DOT_ENUMERATOR
        return DOT_SENTENCE_END

    def sentence_start(self, right: str) -> bool:
        """``right`` begins a sentence when its first character is a capital letter, an opening
        quote or an opening bracket."""
        text = right.lstrip(" ")
        if not text:
            return False
        first = text[0]
        if first in SENTENCE_OPENERS:
            return True
        return is_upper_letter(first)

    # -- years --------------------------------------------------------------------------------
    def year_context(self, left: tuple[str, ...], right: str) -> bool:
        if left:
            word = fold(left[0])
            if word in self.year_left or word.rstrip(".") in self.year_left:
                return True
        first = right.lstrip(" ")
        end = first.find(" ")
        if end >= 0:
            first = first[:end]
        first = first.rstrip(TRAILING_PUNCT)
        return bool(first) and first in self.year_right

    # -- letters glued to a number -----------------------------------------------------------
    def attached_suffix(self, number: str, glue: str, chain: str) -> Suffix:
        if glue == "%":
            return Suffix(SUFFIX_NONE)
        elements = tuple(chain.split("-"))
        head = elements[0]
        if glue == "-":
            if len(elements) == 1 and head in self.units:
                return Suffix(SUFFIX_UNIT, glue, chain, unit=head)
            return Suffix(SUFFIX_COMPOUND, glue, chain, elements=elements)
        # glue "": letters directly after the digits
        plain = number.replace(",", "").replace(NBSP, "")
        apostrophe = plain.startswith("'")
        # ``1990s``, ``1990's``, ``'90s``: the plural of the number words (E6)
        if fold(chain) in ("s", "'s") and "." not in plain:
            digits = plain.lstrip("'")
            kind = SUFFIX_DECADE if (apostrophe or len(digits) == 4) else SUFFIX_PLURAL
            return Suffix(kind, glue, chain)
        if apostrophe or chain.startswith("'"):
            return Suffix(SUFFIX_NONE)
        if fold(chain) in self.ordinal_suffixes:
            return Suffix(SUFFIX_ORDINAL, glue, chain)
        if len(elements) == 1 and head in self.units and head not in self.units_spaced_only:
            return Suffix(SUFFIX_UNIT, glue, chain, unit=head)
        if chain == "x":
            return Suffix(SUFFIX_WORD, glue, chain, elements=elements)
        if is_upper(head) and head not in self.stoplist:
            return Suffix(SUFFIX_IDENTIFIER, glue, chain, elements=elements)
        return Suffix(SUFFIX_WORD, glue, chain, elements=elements)

    # -- grammar ------------------------------------------------------------------------------
    def case_hint(self, left: tuple[str, ...], cls: str) -> str:
        """English has no grammatical case: always ``CASE_NONE``."""
        return CASE_NONE

    def one_form(self, right: str) -> str:
        return self.one_word

    def abbrev_guard(self, token: str, left: tuple[str, ...], right: str) -> str:
        """``Mr.``, ``fig.``, ``e.g.`` (two-word forms arrive as ``left[0] + token``) keep their
        dot; ``No.``, ``p.``, ``c.``, ``sec.`` keep it only before a digit."""
        candidates = [token]
        if left and left[0].endswith("."):
            candidates.append(left[0] + token)
        for cand in candidates:
            if cand in self.abbrev or fold(cand) in self.abbrev_fold:
                return GUARD_KEEP_DOT
        first = right.lstrip(" ")[:1]
        before_digit = bool(first) and is_ascii_digit(first)
        if before_digit:
            for cand in candidates:
                if cand in self.abbrev_before_digit or fold(cand) in self.abbrev_before_digit_fold:
                    return GUARD_KEEP_DOT
        return GUARD_SENTENCE_END


__all__ = ["EnglishHooks", "SENTENCE_OPENERS"]

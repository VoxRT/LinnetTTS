"""German ``LangHooks``: the context decisions the scanner delegates to the language.

All word lists come from ``lexicon.json`` (``sentence_starters``, ``case_en``,
``case_en_prep_der``, ``case_e``, ``case_es``, ``unit_dat_left``, ``year_left``, ``year_right``,
``abbrev_guard``, ``months``, ``month_abbr``, ``units``, ``scales``, ``coordinators``,
``percent_stem``, ``decade_suffixes``). Matching is exact (case-sensitive) unless stated
otherwise.
"""

from __future__ import annotations

from ...classes import (
    CASE_DAT,
    CASE_EIN,
    CASE_NOM,
    CASE_NONE,
    CLS_MEASURE,
    CLOSING_PUNCT,
    DOT_ENUMERATOR,
    DOT_ORDINAL,
    DOT_SENTENCE_END,
    GUARD_KEEP_DOT,
    GUARD_SENTENCE_END,
    OPENING_PUNCT,
    SUFFIX_COMPOUND,
    SUFFIX_DECADE,
    SUFFIX_IDENTIFIER,
    SUFFIX_NONE,
    SUFFIX_PERCENT,
    SUFFIX_SCALE,
    SUFFIX_UNIT,
    SUFFIX_WORD,
    Suffix,
)
from ...tokens import fold, is_latin_letter, is_lower, is_upper_letter
from ..base import DotContext, LangHooks


def first_word(text: str) -> tuple[str, str]:
    """First word of ``text`` after transparent quotes/brackets: ``(letters, letters_with_dot)``.
    The second form carries an attached trailing ``.`` when present (``"Okt."``)."""
    i = 0
    n = len(text)
    while i < n and (text[i] == " " or text[i] in OPENING_PUNCT or text[i] in CLOSING_PUNCT):
        i += 1
    j = i
    while j < n and is_latin_letter(text[j]):
        j += 1
    word = text[i:j]
    if word and j < n and text[j] == ".":
        return word, word + "."
    return word, word


class GermanHooks(LangHooks):
    def __init__(self, patterns: dict, lexicon: dict):
        super().__init__(patterns, lexicon)
        self.percent_stem: str = lexicon["percent_stem"]
        self.decade_suffixes = frozenset(lexicon["decade_suffixes"])
        self.coordinators = frozenset(lexicon["coordinators"])
        self.starters = frozenset(lexicon["sentence_starters"])
        self.months = frozenset(lexicon["months"])
        abbr = lexicon["month_abbr"]
        self.month_abbr = frozenset(abbr) | frozenset(k.rstrip(".") for k in abbr)
        self.weekdays = frozenset(lexicon["weekdays"]) | frozenset(lexicon.get("weekday_abbr", ()))
        self.case_en = frozenset(lexicon["case_en"])
        self.case_en_prep_der = frozenset(lexicon["case_en_prep_der"])
        self.case_e = frozenset(lexicon["case_e"])
        self.case_es = frozenset(lexicon["case_es"])
        self.case_words = self.case_en | self.case_en_prep_der | self.case_e | self.case_es
        self.unit_dat_left = frozenset(lexicon["unit_dat_left"])
        self.year_left = frozenset(fold(w) for w in lexicon["year_left"])
        self.year_right = tuple(lexicon["year_right"])
        self.abbrevs = frozenset(lexicon["abbrev_guard"])
        self.units = lexicon["units"]
        self.scales = lexicon["scales"]
        self.currency_surfaces: set[str] = set()
        for entry in lexicon["currencies"].values():
            self.currency_surfaces.update(entry.get("symbols", ()))
            self.currency_surfaces.update(entry.get("words", ()))
        self.dotted_keep = frozenset(
            k for k in list(abbr) + list(self.units) + list(self.scales) if k.endswith(".")
        )

    # -- dots ---------------------------------------------------------------------------------

    def dot_after_number(self, left: tuple[str, ...], right: str, ctx: DotContext) -> str:
        word, dotted = first_word(right)
        # 1. a month name or abbreviation follows: the dot is the day marker
        if word and (word in self.months or dotted in self.month_abbr or word in self.month_abbr):
            return DOT_ORDINAL
        w0 = left[0] if left else ""
        w1 = left[1] if len(left) > 1 else ""
        at_end = right == "" or self._closes_sentence(right)
        # ``bis`` is both a case word (before an ordinal day) and the end of a count
        # (``bis 3.``): before a sentence end the number is a cardinal
        if fold(w0) == "bis" and (at_end or self.sentence_start(right)):
            return DOT_SENTENCE_END
        # 2. an article, pronoun or preposition before the number makes it an ordinal
        if w0 in self.case_en or w0 in self.case_e or w0 in self.case_es:
            return DOT_ORDINAL
        if w0 == "der" and w1 in self.case_en_prep_der:
            return DOT_ORDINAL
        # 3. list item at the start of a line
        if ctx.line_start and ctx.n_enum_lines >= ctx.enumerator_min_lines:
            return DOT_ENUMERATOR
        # 4. end of the input or of the sentence
        if at_end or self.sentence_start(right):
            return DOT_SENTENCE_END
        # 5. default: ordinal
        return DOT_ORDINAL

    def _closes_sentence(self, right: str) -> bool:
        i = 0
        while i < len(right) and right[i] in CLOSING_PUNCT:
            i += 1
        if i == 0:
            return False
        rest = right[i:].lstrip(" ")
        return rest == "" or self.sentence_start(rest)

    def sentence_start(self, right: str) -> bool:
        word, _ = first_word(right)
        return bool(word) and word in self.starters

    # -- years --------------------------------------------------------------------------------

    def year_context(self, left: tuple[str, ...], right: str) -> bool:
        if left:
            w0 = left[0]
            if fold(w0) in self.year_left:
                return True
            if w0 in self.months or w0 in self.month_abbr:
                return True
            if len(left) > 1 and fold(f"{left[1]} {w0}") in self.year_left:
                return True
        for marker in self.year_right:
            if right.startswith(marker):
                return True
        return False

    # -- suffixes -----------------------------------------------------------------------------

    def attached_suffix(self, number: str, glue: str, chain: str) -> Suffix:
        elements = tuple(chain.split("-"))
        first = elements[0]
        last = elements[-1]
        if glue == "%":
            if first.startswith("ig") and len(elements) == 1:
                return Suffix(SUFFIX_PERCENT, glue, chain, ending=first[2:])
            return Suffix(SUFFIX_NONE)
        if glue == "-":
            if first.startswith(self.percent_stem) and len(elements) == 1:
                return Suffix(SUFFIX_PERCENT, glue, chain, ending=first[len(self.percent_stem):])
            if len(elements) == 1:
                if first in self.units:
                    return Suffix(SUFFIX_UNIT, glue, chain, unit=first)
                if first in self.currency_surfaces:
                    return Suffix(SUFFIX_COMPOUND, glue, chain, elements=elements)
                return Suffix(SUFFIX_WORD, glue, chain, elements=elements)
            if _capital(last):
                return Suffix(SUFFIX_COMPOUND, glue, chain, elements=elements)
            return Suffix(SUFFIX_WORD, glue, chain, elements=elements)
        # glue "": letters directly after the digits
        if chain.startswith("'"):
            # ``1990's`` is an English form; German does not use it
            return Suffix(SUFFIX_NONE)
        if first in self.decade_suffixes:
            return Suffix(SUFFIX_DECADE, glue, chain, ending=first[2:], elements=elements[1:])
        if first in self.units and len(elements) == 1:
            return Suffix(SUFFIX_UNIT, glue, chain, unit=first)
        if first in self.scales and len(elements) == 1:
            return Suffix(SUFFIX_SCALE, glue, chain, scale_exp=int(self.scales[first]["exp"]))
        if len(elements) >= 2 and _capital(last) and (first in self.units or first in self.currency_surfaces):
            return Suffix(SUFFIX_COMPOUND, glue, chain, elements=elements)
        if len(elements) == 1 and is_lower(first) and len(first) >= 3:
            return Suffix(SUFFIX_WORD, glue, chain, elements=elements)
        return Suffix(SUFFIX_IDENTIFIER, glue, chain)

    # -- case ---------------------------------------------------------------------------------

    def case_hint(self, left: tuple[str, ...], cls: str) -> str:
        """Ordinals, dates and money: dative after ``am``/``im``/``dem``..., nominative after
        ``der``/``die``/``das``, ``-es`` after ``ein``/``kein``.... A measure (``vor 1 Jahr``) takes
        the dative only after a preposition from ``unit_dat_left``."""
        if cls == CLS_MEASURE:
            return CASE_DAT if left and left[0] in self.unit_dat_left else CASE_NONE
        w0 = left[0] if left else ""
        w1 = left[1] if len(left) > 1 else ""
        if not w0:
            return CASE_NONE
        # a coordinated second number (``am 15. und 16. Mai``) takes the case of the first
        if w0 in self.coordinators:
            return self.case_hint(left[1:], cls)
        if w0 in self.case_en:
            return CASE_DAT
        if w0 == "der":
            if w1 in self.case_en_prep_der:
                return CASE_DAT
            # a noun before ``der`` (``Spieler der 3. Liga``, ``Ende der 2. Runde``): genitive or
            # dative feminine, ending ``-en``; a weekday or a sentence starter keeps the nominative
            if _capital(w1) and w1 not in self.starters and w1 not in self.case_words \
                    and w1 not in self.weekdays and not w1.endswith("."):
                return CASE_DAT
        if w0 in self.case_e:
            return CASE_NOM
        if w0 in self.case_es:
            return CASE_EIN
        return CASE_NONE

    # -- one ----------------------------------------------------------------------------------

    def one_form(self, right: str) -> str:
        word, _ = first_word(right)
        if _capital(word) and word not in self.starters:
            return self.lexicon["one_bound"]
        return self.lexicon["ones"][1]

    # -- abbreviations ------------------------------------------------------------------------

    def abbrev_guard(self, token: str, left: tuple[str, ...], right: str) -> str:
        if token in self.abbrevs or token in self.dotted_keep:
            return GUARD_KEEP_DOT
        if left and (f"{left[0]} {token}" in self.abbrevs or f"{left[0]}{token}" in self.abbrevs):
            return GUARD_KEEP_DOT
        return GUARD_SENTENCE_END


def _capital(word: str) -> bool:
    """The word starts with an upper-case letter."""
    return bool(word) and is_upper_letter(word[0])


__all__ = ["GermanHooks", "first_word"]

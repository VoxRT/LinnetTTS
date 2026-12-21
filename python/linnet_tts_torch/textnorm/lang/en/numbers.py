"""Number words for English.

Pure functions over digit strings (ASCII ``0-9`` only) and the lexicon tables. Every result is
a run of lower-case words separated by single spaces: US style, no hyphen inside a compound
numeral and no ``and`` inside a cardinal (``one hundred twenty three``).
"""

from __future__ import annotations

NBSP = " "

# Punctuation stripped from the end of a word before a table lookup.
TRAILING_PUNCT = ".,;:!?)\"”’'"


class NumberWords:
    """Cardinals, ordinals, year pairs, digit strings and plurals from the ``en`` lexicon."""

    def __init__(self, lexicon: dict):
        self.ones: list[str] = list(lexicon["ones"])               # zero .. nineteen
        self.tens: dict[str, str] = dict(lexicon["tens"])           # "2" -> twenty .. "9" -> ninety
        self.scale_words: list[str] = list(lexicon["scale_words"])  # "", thousand, million, ...
        self.hundred: str = lexicon["hundred"]
        self.ordinal_irregular: dict[str, str] = dict(lexicon["ordinal_irregular"])
        self.zero: str = lexicon.get("digit_zero", "zero")
        self.oh: str = lexicon.get("digit_oh", "oh")

    # -- cardinals ---------------------------------------------------------------------------
    def cardinal(self, digits: str) -> str:
        """``"1234"`` -> ``one thousand two hundred thirty four``; ``"0"`` -> ``zero``. A run
        longer than the scale table is read digit by digit."""
        stripped = digits.lstrip("0")
        if not stripped:
            return self.zero
        groups: list[int] = []
        rest = stripped
        while rest:
            groups.append(int(rest[-3:]))
            rest = rest[:-3]
        if len(groups) > len(self.scale_words):
            return self.digit_by_digit(digits)
        words: list[str] = []
        for idx in range(len(groups) - 1, -1, -1):
            group = groups[idx]
            if group == 0:
                continue
            words.extend(self._below_thousand(group))
            if idx:
                words.append(self.scale_words[idx])
        return " ".join(words)

    def _below_thousand(self, value: int) -> list[str]:
        words: list[str] = []
        hundreds, rest = divmod(value, 100)
        if hundreds:
            words.append(self.ones[hundreds])
            words.append(self.hundred)
        if rest >= 20:
            tens, ones = divmod(rest, 10)
            words.append(self.tens[str(tens)])
            if ones:
                words.append(self.ones[ones])
        elif rest:
            words.append(self.ones[rest])
        return words

    def scale_word(self, exp: int) -> str:
        """Power of ten -> scale word (``3`` -> thousand, ``6`` -> million). An exponent that is
        not a multiple of three or lies outside the table is read as a cardinal power of ten."""
        if exp % 3 == 0 and 0 < exp // 3 < len(self.scale_words):
            return self.scale_words[exp // 3]
        return self.cardinal("1" + "0" * exp)

    # -- digits ------------------------------------------------------------------------------
    def digit_by_digit(self, digits: str) -> str:
        """``"007"`` -> ``zero zero seven``."""
        return " ".join(self.zero if ch == "0" else self.ones[int(ch)] for ch in digits)

    # -- years and four-digit codes ----------------------------------------------------------
    def year(self, digits: str) -> str:
        """Four digits ``AB CD`` read in pairs: ``1999`` -> ``nineteen ninety nine``, ``1900`` ->
        ``nineteen hundred``, ``2000`` -> ``two thousand``, ``2005`` -> ``two thousand five``,
        ``1905`` -> ``nineteen oh five``, ``2010`` -> ``twenty ten``. Any other length is a
        cardinal; a leading zero makes the run digit by digit."""
        if len(digits) != 4:
            return self.cardinal(digits)
        if digits[0] == "0":
            return self.digit_by_digit(digits)
        ab, cd = digits[:2], digits[2:]
        thousands = ab[1] == "0"
        if cd == "00":
            if thousands:
                return f"{self.ones[int(ab[0])]} {self.scale_words[1]}"
            return f"{self.cardinal(ab)} {self.hundred}"
        if cd[0] == "0":
            if thousands:
                return f"{self.ones[int(ab[0])]} {self.scale_words[1]} {self.ones[int(cd[1])]}"
            return f"{self.cardinal(ab)} {self.oh} {self.ones[int(cd[1])]}"
        return f"{self.cardinal(ab)} {self.cardinal(cd)}"

    # -- derived forms -----------------------------------------------------------------------
    def ordinal_of(self, words: str) -> str:
        """Cardinal words -> ordinal words by changing the last word: irregular table, ``y`` ->
        ``ieth``, else ``+th`` (``twenty one`` -> ``twenty first``, ``forty`` -> ``fortieth``)."""
        parts = words.split(" ")
        last = parts[-1]
        irregular = self.ordinal_irregular.get(last)
        if irregular is not None:
            parts[-1] = irregular
        elif last.endswith("y"):
            parts[-1] = last[:-1] + "ieth"
        else:
            parts[-1] = last + "th"
        return " ".join(parts)

    def ordinal(self, digits: str) -> str:
        return self.ordinal_of(self.cardinal(digits))

    def plural_of(self, words: str) -> str:
        """Cardinal words -> plural noun (``ninety`` -> ``nineties``, ``hundred`` -> ``hundreds``).
        A round number loses its leading ``one`` (``one hundred`` -> ``hundreds``)."""
        parts = words.split(" ")
        if len(parts) == 2 and parts[0] == self.ones[1]:
            parts = parts[1:]
        last = parts[-1]
        if last.endswith("y"):
            parts[-1] = last[:-1] + "ies"
        else:
            parts[-1] = last + "s"
        return " ".join(parts)


__all__ = ["NBSP", "TRAILING_PUNCT", "NumberWords"]

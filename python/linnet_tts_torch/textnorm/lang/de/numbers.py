"""German number spelling: cardinals, ordinal stems and year forms.

Everything here is table driven from ``lexicon.json`` (``ones``, ``one_bound``, ``tens``,
``hundred``, ``thousand``, ``and``, ``scale_words``, ``ordinal_stems``, ``ordinal_suffix_lt20``,
``ordinal_suffix_ge20``). A cardinal below one million is one word
(``viertausendsiebenhunderteinundzwanzig``); scale words from one million up are separate words
(``zwei Millionen fünfhunderttausend``).

``lead_ein`` controls the leading ``ein`` before ``hundert``/``tausend`` at the very start of a
word: ``eintausend`` (default) versus ``tausend`` inside hyphen compounds and suffixed forms
(``Hundert-Meter-Lauf``, ``hundertprozentig``). An inner one is always ``ein``
(``eintausendeinhundert``).
"""

from __future__ import annotations


class NumberWords:
    def __init__(self, lexicon: dict):
        self.ones: list[str] = list(lexicon["ones"])
        self.one_bound: str = lexicon["one_bound"]
        self.tens: dict[str, str] = dict(lexicon["tens"])
        self.hundred: str = lexicon["hundred"]
        self.thousand: str = lexicon["thousand"]
        self.conj: str = lexicon["and"]
        self.scales: list[dict] = sorted(lexicon["scale_words"], key=lambda s: -int(s["exp"]))
        self.scale_by_exp: dict[int, dict] = {int(s["exp"]): s for s in self.scales}
        self.ordinal_stems: dict[str, str] = dict(lexicon["ordinal_stems"])
        self.suffix_lt20: str = lexicon["ordinal_suffix_lt20"]
        self.suffix_ge20: str = lexicon["ordinal_suffix_ge20"]

    # -- cardinals ---------------------------------------------------------------------------

    def cardinal(self, n: int, lead_ein: bool = True, final: bool = True) -> str:
        """Words for a non-negative integer. ``final`` is False when the number continues
        inside a larger word (``ein`` instead of ``eins`` for 1)."""
        if n == 0:
            return self.ones[0]
        if n == 1:
            return self.ones[1] if final else self.one_bound
        if n < 1_000_000:
            return self._below_million(n, lead_ein, final)
        parts: list[str] = []
        first = True
        for scale in self.scales:
            exp = int(scale["exp"])
            count = (n // 10 ** exp) % 1000
            if count == 0:
                continue
            if count == 1:
                parts.append(scale["one"])
            else:
                parts.append(self._below_thousand(count, lead_ein if first else True, False) + " " + scale["many"])
            first = False
        rest = n % 1_000_000
        if rest:
            parts.append(self._below_million(rest, True, final))
        return " ".join(parts)

    def _below_million(self, n: int, lead_ein: bool, final: bool) -> str:
        thousands, rest = divmod(n, 1000)
        word = ""
        if thousands:
            if thousands == 1:
                word = (self.one_bound if lead_ein else "") + self.thousand
            else:
                word = self._below_thousand(thousands, lead_ein, False) + self.thousand
        if rest:
            word += self._below_thousand(rest, True if thousands else lead_ein, final)
        return word

    def _below_thousand(self, n: int, lead_ein: bool, final: bool) -> str:
        h, r = divmod(n, 100)
        word = ""
        if h:
            if h == 1:
                word = (self.one_bound if lead_ein else "") + self.hundred
            else:
                word = self.ones[h] + self.hundred
        if r:
            word += self._below_hundred(r, final)
        return word

    def _below_hundred(self, n: int, final: bool) -> str:
        if n == 1:
            return self.ones[1] if final else self.one_bound
        if n < 20:
            return self.ones[n]
        t, u = divmod(n, 10)
        tens = self.tens[str(t)]
        if u == 0:
            return tens
        unit = self.one_bound if u == 1 else self.ones[u]
        return unit + self.conj + tens

    # -- ordinals ----------------------------------------------------------------------------

    def ordinal_stem(self, n: int, lead_ein: bool = True) -> str:
        """Stem without ending: ``erst``, ``zweit``, ``zwanzigst``, ``einhunderterst``."""
        if n < 20:
            stem = self.ordinal_stems.get(str(n))
            if stem is not None:
                return stem
            return self.ones[n] + self.suffix_lt20
        last = n % 100
        if 1 <= last < 20:
            head = self.cardinal(n - last, lead_ein, final=False)
            return head + self.ordinal_stem(last)
        return self.cardinal(n, lead_ein, final=False) + self.suffix_ge20

    # -- years -------------------------------------------------------------------------------

    def year(self, y: int) -> str:
        """``1066`` -> ``tausendsechsundsechzig``, ``1999`` -> ``neunzehnhundertneunundneunzig``,
        ``2019`` -> ``zweitausendneunzehn`` (cardinal)."""
        if 1000 <= y <= 1099:
            rest = y - 1000
            return self.thousand + (self._below_hundred(rest, True) if rest else "")
        if 1100 <= y <= 1999:
            hh, rest = divmod(y, 100)
            return self._below_hundred(hh, False) + self.hundred + (self._below_hundred(rest, True) if rest else "")
        return self.cardinal(y, lead_ein=True)

    # -- digits ------------------------------------------------------------------------------

    def digit(self, ch: str) -> str:
        return self.ones[ord(ch) - ord("0")]


__all__ = ["NumberWords"]

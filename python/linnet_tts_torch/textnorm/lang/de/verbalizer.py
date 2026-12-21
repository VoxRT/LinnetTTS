"""German ``Verbalizer``: typed records -> words.

Spelling of the numbers themselves lives in :mod:`.numbers`; this module decides which form
each record class takes (ordinal endings by case, money minor units, unit forms, decades,
hyphen compounds, ...). Every method returns the span text only, without surrounding
punctuation, and never emits a digit.
"""

from __future__ import annotations

from ...classes import (
    CASE_DAT,
    CASE_EIN,
    CASE_NOM,
    SUFFIX_COMPOUND,
    SUFFIX_DECADE,
    SUFFIX_PERCENT,
    SUFFIX_WORD,
    Cardinal,
    Date,
    Decimal,
    Digits,
    FractionGlyph,
    Identifier,
    Measure,
    Money,
    Num,
    Ordinal,
    Percent,
    Range,
    Suffixed,
    Telephone,
    Time,
    Version,
    Year,
)
from ..base import SpanContext, Verbalizer
from .hooks import DeHooks
from .numbers import NumberWords

_PERCENT_STEM = "prozentig"
_ARTICLES = ("ein ", "eine ", "einem ", "einer ")


def _capitalize(word: str) -> str:
    return word[:1].upper() + word[1:]


def _strip_article(form: str) -> str:
    for article in _ARTICLES:
        if form.startswith(article):
            return form[len(article):]
    return form


class DeVerbalizer(Verbalizer):
    def __init__(self, patterns: dict, lexicon: dict, hooks: DeHooks):
        super().__init__(patterns, lexicon)
        self.hooks = hooks
        self.words = NumberWords(lexicon)
        self.units: dict[str, list[str]] = lexicon["units"]
        self.one_dat: dict[str, str] = lexicon["one_dat"]
        self.months: list[str] = lexicon["months"]
        self.currencies: dict[str, dict] = lexicon["currencies"]
        self.currency_by_surface: dict[str, str] = {}
        for code, entry in self.currencies.items():
            for s in list(entry.get("symbols", ())) + list(entry.get("words", ())):
                self.currency_by_surface[s] = code
        self.decimal_word = self._connective("decimal")
        self.dotted_word = self._connective("dotted")
        self.time_word = self._connective("time")
        self.minus_word = self._connective("minus")
        self.plus_word = self._connective("plus")

    # -- shared helpers ----------------------------------------------------------------------

    def _sign(self, num: Num) -> str:
        if num.sign == "-":
            return self.minus_word + " "
        if num.sign == "+":
            return self.plus_word + " "
        return ""

    def _int(self, num: Num) -> int:
        return int(num.digits) if num.digits else 0

    def _is_plain_one(self, num: Num) -> bool:
        return num.digits == "1" and num.frac is None and num.scale_exp is None

    def _frac_words(self, frac: str) -> str:
        return " ".join(self.words.digit(ch) for ch in frac)

    def _scale(self, exp: int | None) -> dict | None:
        return self.words.scale_by_exp.get(exp) if exp is not None else None

    def _number(self, num: Num, lead_ein: bool = True, one_word: str = "") -> str:
        """Sign + integer or decimal + scale word; ``one_word`` overrides a plain 1."""
        if num.frac is not None:
            return self._sign(num) + self._decimal_body(num)
        scale = self._scale(num.scale_exp)
        n = self._int(num)
        if num.scale_exp is not None:
            if scale is None:
                return self._sign(num) + self.words.cardinal(n * 10 ** num.scale_exp, lead_ein)
            if n == 1:
                return self._sign(num) + scale["one"]
            return self._sign(num) + self.words.cardinal(n, lead_ein) + " " + scale["many"]
        if n == 1:
            return self._sign(num) + (one_word or self.words.ones[1])
        return self._sign(num) + self.words.cardinal(n, lead_ein)

    def _decimal_body(self, num: Num) -> str:
        head = self.words.cardinal(self._int(num), lead_ein=True)
        text = f"{head} {self.decimal_word} {self._frac_words(num.frac or '')}"
        scale = self._scale(num.scale_exp)
        if scale is not None:
            text += " " + scale["many"]
        elif num.scale_exp is not None:
            text += " " + num.scale_text
        return text

    def _ordinal_word(self, n: int, case: str, date_day: bool, lead_ein: bool = True) -> str:
        if date_day:
            if case == CASE_DAT:
                ending = "en"
            elif case == CASE_NOM:
                ending = "e"
            else:
                ending = self.lexicon["ordinal_date_default_ending"]
        else:
            if case == CASE_DAT:
                ending = "en"
            elif case == CASE_EIN:
                ending = "es"
            else:
                ending = self.lexicon["ordinal_default_ending"]
        return self.words.ordinal_stem(n, lead_ein) + ending

    def _year_text(self, text: str) -> str:
        if len(text) == 4:
            return self.words.year(int(text))
        return self.words.cardinal(int(text))

    # -- numbers -----------------------------------------------------------------------------

    def cardinal(self, rec: Cardinal, ctx: SpanContext) -> str:
        return self._number(rec.value, one_word=rec.one_form)

    def ordinal(self, rec: Ordinal, ctx: SpanContext) -> str:
        return self._sign(rec.value) + self._ordinal_word(self._int(rec.value), rec.case, rec.date_day)

    def decimal(self, rec: Decimal, ctx: SpanContext) -> str:
        return self._sign(rec.value) + self._decimal_body(rec.value)

    def year(self, rec: Year, ctx: SpanContext) -> str:
        return self._sign(rec.value) + self.words.year(self._int(rec.value))

    def digits(self, rec: Digits, ctx: SpanContext) -> str:
        return self._frac_words(rec.digits)

    # -- numbers with a unit -----------------------------------------------------------------

    def percent(self, rec: Percent, ctx: SpanContext) -> str:
        one, many = self.units[rec.marker]
        if self._is_plain_one(rec.value):
            return self._sign(rec.value) + one
        return f"{self._number(rec.value)} {many}"

    def money(self, rec: Money, ctx: SpanContext) -> str:
        forms = self.currencies[rec.currency]["forms"]
        num = rec.value
        sign = self._sign(num)
        if rec.minor_only:
            minor = forms.get("minor_many") or forms["many"]
            if self._is_plain_one(num):
                return sign + (forms.get("minor_one") or forms["one"])
            return f"{sign}{self._number(num)} {minor}"
        if num.scale_exp is not None:
            return f"{sign}{self._number(num)} {forms['many']}"
        if num.frac is None:
            if self._is_plain_one(num):
                return sign + forms["one"]
            return f"{sign}{self.words.cardinal(self._int(num))} {forms['many']}"
        frac = num.frac
        if len(frac) == 1:
            frac += "0"
        if len(frac) != 2 or not forms.get("minor_many"):
            return f"{sign}{self._decimal_body(num)} {forms['many']}"
        whole = self._int(num)
        minor = int(frac)
        if whole == 0:
            if minor == 0:
                return f"{sign}{self.words.ones[0]} {forms['many']}"
            return sign + self._minor(minor, forms)
        head = forms["one"] if whole == 1 else f"{self.words.cardinal(whole)} {forms['many']}"
        if minor == 0:
            return sign + head
        if minor < 10:
            return f"{sign}{head} {self._minor(minor, forms)}"
        return f"{sign}{head} {self.words.cardinal(minor)}"

    def _minor(self, minor: int, forms: dict) -> str:
        if minor == 1:
            return forms["minor_one"]
        return f"{self.words.cardinal(minor)} {forms['minor_many']}"

    def measure(self, rec: Measure, ctx: SpanContext) -> str:
        one, many = self.units[rec.unit]
        num = rec.value
        if self._is_plain_one(num):
            if self.hooks.measure_dative(ctx.left) and rec.unit in self.one_dat:
                return self._sign(num) + self.one_dat[rec.unit]
            return self._sign(num) + one
        return f"{self._number(num)} {many}"

    # -- dates and times ---------------------------------------------------------------------

    def date(self, rec: Date, ctx: SpanContext) -> str:
        day = self._ordinal_word(int(rec.day), rec.case, date_day=True)
        text = f"{day} {self.months[rec.month - 1]}"
        if rec.year is not None:
            text += " " + self._year_text(rec.year)
        return text

    def time(self, rec: Time, ctx: SpanContext) -> str:
        if rec.duration:
            parts: list[str] = []
            for value, unit in ((rec.hour, "Stunden"), (rec.minute, "Minuten"), (rec.second, "Sekunden")):
                n = int(value) if value else 0
                if n == 0:
                    continue
                one, many = self.units[unit]
                parts.append(one if n == 1 else f"{self.words.cardinal(n)} {many}")
            if not parts:
                return f"{self.words.ones[0]} {self.units['Sekunden'][1]}"
            return " ".join(parts)
        hour = int(rec.hour)
        hour_word = self.words.one_bound if hour == 1 else self.words.cardinal(hour)
        text = f"{hour_word} {self.time_word}"
        if rec.minute is not None and int(rec.minute) != 0:
            text += " " + self.words.cardinal(int(rec.minute))
        return text

    # -- codes -------------------------------------------------------------------------------

    def telephone(self, rec: Telephone, ctx: SpanContext) -> str:
        groups: list[str] = []
        if rec.country_code:
            groups.append(f"{self.plus_word} {self.words.cardinal(int(rec.country_code))}")
        for g in rec.groups:
            groups.append(self._frac_words(g))
        return ", ".join(groups)

    def version(self, rec: Version, ctx: SpanContext) -> str:
        comps = [self._digit_block(c) for c in rec.components]
        text = f" {self.dotted_word} ".join(comps)
        if rec.prefix:
            return f"{rec.prefix} {text}"
        return text

    def _digit_block(self, block: str) -> str:
        if len(block) > 1 and block.startswith("0"):
            return self._frac_words(block)
        return self.words.cardinal(int(block))

    def identifier(self, rec: Identifier, ctx: SpanContext) -> str:
        out = ""
        prev_kind = ""
        pending_glue = ""
        for part in rec.parts:
            if part.kind == "glue":
                pending_glue = part.text
                continue
            text = self._digit_block(part.text) if part.kind == "digits" else part.text
            if out:
                if pending_glue == "-" and prev_kind == "letters" and part.kind == "letters":
                    out += "-"
                else:
                    out += " "
            out += text
            prev_kind = part.kind
            pending_glue = ""
        return out

    # -- suffixed forms ----------------------------------------------------------------------

    def with_suffix(self, rec: Suffixed, ctx: SpanContext) -> str:
        sfx = rec.suffix
        num = rec.value
        if sfx.kind == SUFFIX_DECADE:
            n = self._int(num)
            base = self.words.year(n) if len(num.digits) == 4 and 1100 <= n <= 2099 else self.words.cardinal(n, lead_ein=False)
            text = base + "er" + sfx.ending
            if sfx.elements:
                text += " " + "-".join(sfx.elements)
            return text
        base = self._number(num, lead_ein=False, one_word=self.words.one_bound)
        if sfx.kind == SUFFIX_PERCENT:
            return base + _PERCENT_STEM + sfx.ending
        if sfx.kind == SUFFIX_COMPOUND:
            is_one = self._is_plain_one(num)
            elems = [self._compound_element(e, is_one) for e in sfx.elements]
            return "-".join([_capitalize(base)] + elems)
        if sfx.kind == SUFFIX_WORD:
            elems = list(sfx.elements) or [sfx.chain]
            first = elems[0]
            if first[:1].isupper():
                text = _capitalize(base) + first[:1].lower() + first[1:]
            else:
                text = base + first
            if len(elems) > 1:
                text += "-" + "-".join(elems[1:])
            return text
        # unit not in the table, plural, identifier fallback: number and chain as written
        return f"{base} {sfx.chain}"

    def _compound_element(self, element: str, is_one: bool) -> str:
        if element in self.units:
            one, many = self.units[element]
            return _strip_article(one) if is_one else many
        code = self.currency_by_surface.get(element)
        if code is not None:
            forms = self.currencies[code]["forms"]
            return _strip_article(forms["one"]) if is_one else forms["many"]
        return element

    # -- symbols and ranges ------------------------------------------------------------------

    def fraction_glyph(self, rec: FractionGlyph, ctx: SpanContext) -> str:
        if rec.whole is not None and rec.glyph == "½":
            whole = self.words.cardinal(self._int(rec.whole), lead_ein=True, final=False)
            return whole + self.lexicon["symbols"]["½"]
        if rec.whole is not None:
            word = self.lexicon["symbols"].get(rec.glyph, "")
            return f"{self._number(rec.whole)} {word}".strip()
        return super().fraction_glyph(rec, ctx)

    def range_join(self, left: str, right: str, rec: Range, ctx: SpanContext) -> str:
        if rec.joiner == "word":
            word = rec.joiner_text
        elif rec.opener:
            word = self._connective("range_between")
        else:
            word = self._connective("range")
        return f"{left} {word} {right}"


__all__ = ["DeVerbalizer"]

"""``Verbalizer`` for English: typed records -> words.

Conventions (language specification, part C): words separated by single spaces, no hyphen
produced by the verbalizer itself (a hyphen in the output always comes from the input), no
``and`` inside a cardinal; ``and`` joins dollars and cents. The only punctuation produced here
is the comma between telephone groups and the comma of ``Month ordinal, year``.
"""

from __future__ import annotations

from ...classes import (
    SUFFIX_COMPOUND,
    SUFFIX_DECADE,
    SUFFIX_IDENTIFIER,
    SUFFIX_ORDINAL,
    SUFFIX_PERCENT,
    SUFFIX_PLURAL,
    SUFFIX_SCALE,
    SUFFIX_UNIT,
    SUFFIX_WORD,
    Cardinal,
    Date,
    Decimal,
    Digits,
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
from .numbers import NumberWords


class EnglishVerbalizer(Verbalizer):
    def __init__(self, patterns: dict, lexicon: dict):
        super().__init__(patterns, lexicon)
        self.words = NumberWords(lexicon)
        self.months: list[str] = list(lexicon["months"])
        self.ampm: dict[str, str] = dict(lexicon.get("ampm", {}))
        self.units: dict[str, list[str]] = dict(lexicon.get("units", {}))
        self.currencies: dict[str, dict] = dict(lexicon.get("currencies", {}))
        self.symbols: dict[str, str] = dict(lexicon.get("symbols", {}))
        self.oclock: str = lexicon.get("oclock", "o'clock")
        year_cfg = patterns.get("year", {})
        self.two_digit_year: str = year_cfg.get("two_digit_year", "expand")
        self.two_digit_pivot: int = int(year_cfg.get("two_digit_pivot", 49))
        self.the: str = self._connective("the") or "the"
        self.of: str = self._connective("of") or "of"
        self.point: str = self._connective("point") or "point"
        self.minus: str = self._connective("minus") or "minus"
        self.plus: str = self._connective("plus") or "plus"
        self.hour_words = ("hour", "hours")
        self.minute_words = ("minute", "minutes")
        self.second_words = ("second", "seconds")

    # -- shared number rendering -------------------------------------------------------------
    def _sign(self, sign: str) -> str:
        if sign == "-":
            return self.minus + " "
        if sign == "+":
            return self.plus + " "
        return ""

    def _unsigned(self, num: Num) -> str:
        """Integer part, optional ``point d d``, optional scale word; no sign."""
        parts: list[str] = []
        if num.digits:
            parts.append(self.words.cardinal(num.digits))
        if num.frac is not None:
            parts.append(self.point)
            parts.append(self.words.digit_by_digit(num.frac))
        if num.scale_exp is not None:
            parts.append(self.words.scale_word(num.scale_exp))
        return " ".join(parts)

    def _number(self, num: Num) -> str:
        return self._sign(num.sign) + self._unsigned(num)

    @staticmethod
    def _is_exactly_one(num: Num) -> bool:
        return num.digits == "1" and num.frac is None and num.scale_exp is None

    def _block(self, digits: str) -> str:
        """Digit block of an identifier: 1-3 digits -> cardinal, 4 -> pairs, 5+ -> digits."""
        if len(digits) >= 5 or (len(digits) > 1 and digits[0] == "0"):
            return self.words.digit_by_digit(digits)
        if len(digits) == 4:
            return self.words.year(digits)
        return self.words.cardinal(digits)

    def _year_digits(self, digits: str) -> str:
        """Year as written in a date: two digits are expanded around the pivot."""
        if len(digits) == 2 and self.two_digit_year == "expand":
            century = "20" if int(digits) <= self.two_digit_pivot else "19"
            return self.words.year(century + digits)
        return self.words.year(digits)

    # -- numbers -----------------------------------------------------------------------------
    def cardinal(self, rec: Cardinal, ctx: SpanContext) -> str:
        if rec.value.is_one() and rec.one_form:
            return rec.one_form
        return self._number(rec.value)

    def ordinal(self, rec: Ordinal, ctx: SpanContext) -> str:
        num = rec.value
        if num.frac is not None:
            return self._number(num)
        return self._sign(num.sign) + self.words.ordinal_of(self._unsigned(num))

    def decimal(self, rec: Decimal, ctx: SpanContext) -> str:
        return self._number(rec.value)

    def year(self, rec: Year, ctx: SpanContext) -> str:
        return self._sign(rec.value.sign) + self.words.year(rec.value.digits)

    def digits(self, rec: Digits, ctx: SpanContext) -> str:
        return self.words.digit_by_digit(rec.digits)

    # -- numbers with a unit -----------------------------------------------------------------
    def percent(self, rec: Percent, ctx: SpanContext) -> str:
        word = self.symbols.get(rec.marker, "")
        return f"{self._number(rec.value)} {word}".strip()

    def money(self, rec: Money, ctx: SpanContext) -> str:
        entry = self.currencies.get(rec.currency, {})
        forms = dict(entry.get("forms", {}))
        by_marker = forms.get("by_marker", {})
        if isinstance(by_marker, dict) and rec.marker in by_marker:
            forms.update(by_marker[rec.marker])
        major_sg = forms.get("sg") or ""
        major_pl = forms.get("pl") or major_sg
        minor_sg = forms.get("minor_sg") or ""
        minor_pl = forms.get("minor_pl") or minor_sg
        num = rec.value
        sign = self._sign(num.sign)
        if rec.minor_only:
            unit = minor_sg if self._is_exactly_one(num) else minor_pl
            return f"{sign}{self._unsigned(num)} {unit}".strip()
        if num.frac is None or num.scale_exp is not None or not minor_pl or len(num.frac) > 2:
            unit = major_sg if self._is_exactly_one(num) else major_pl
            return f"{sign}{self._unsigned(num)} {unit}".strip()
        # one or two fraction digits: major unit and minor unit
        major = int(num.digits or "0")
        minor = int(num.frac) * (10 if len(num.frac) == 1 else 1)
        parts: list[str] = []
        if major or not minor:
            parts.append(f"{self.words.cardinal(str(major))} {major_sg if major == 1 else major_pl}")
        if minor:
            parts.append(f"{self.words.cardinal(str(minor))} {minor_sg if minor == 1 else minor_pl}")
        joiner = f" {self._connective('and') or 'and'} "
        return sign + joiner.join(parts)

    def measure(self, rec: Measure, ctx: SpanContext) -> str:
        forms = self.units.get(rec.unit)
        one, many = (forms[0], forms[1]) if forms else (rec.unit, rec.unit)
        number = self._number(rec.value)
        if rec.glue == "-":
            return f"{number}-{one}"
        unit = one if self._is_exactly_one(rec.value) else many
        return f"{number} {unit}"

    # -- dates and times ---------------------------------------------------------------------
    def date(self, rec: Date, ctx: SpanContext) -> str:
        month = self.months[rec.month - 1] if 1 <= rec.month <= 12 else ""
        day = self.words.ordinal(rec.day)
        year = self._year_digits(rec.year) if rec.year else ""
        if rec.form == "numeric":
            return f"{month} {day}, {year}" if year else f"{month} {day}"
        if rec.form == "month_day":
            return f"{month} {day}, {year}" if year else f"{month} {day}"
        if rec.form == "day_of_month":
            text = f"{day} {self.of} {month}"
        else:  # day_month: "the <ordinal> of <Month>", the article only when not already there
            text = f"{day} {self.of} {month}"
            if ctx.left_word(0).casefold() != self.the:
                text = f"{self.the} {text}"
        return f"{text} {year}" if year else text

    def _minutes(self, minute: str) -> str:
        """``05`` -> ``oh five``, ``30`` -> ``thirty``, ``00`` -> ``""``."""
        value = int(minute)
        if value == 0:
            return ""
        if value < 10:
            return f"{self.words.oh} {self.words.ones[value]}"
        return self.words.cardinal(minute)

    def time(self, rec: Time, ctx: SpanContext) -> str:
        if rec.duration:
            return self._duration(rec)
        hour_value = int(rec.hour)
        hour = self.words.cardinal(str(hour_value))
        if rec.ampm:
            marker = self.ampm.get(rec.suffix_text) or ("P M" if rec.ampm == "pm" else "A M")
            minutes = self._minutes(rec.minute) if rec.minute is not None else ""
            return " ".join(p for p in (hour, minutes, marker) if p)
        if rec.minute is None:
            return hour
        military = hour_value >= 13 or (len(rec.hour) == 2 and rec.hour[0] == "0")
        minutes = self._minutes(rec.minute)
        if not minutes:
            if military:
                return f"{hour} {self.words.hundred}"
            return f"{hour} {self.oclock}"
        return f"{hour} {minutes}"

    def _duration(self, rec: Time) -> str:
        parts: list[str] = []
        for value, names in ((rec.hour, self.hour_words), (rec.minute, self.minute_words), (rec.second, self.second_words)):
            if value is None:
                continue
            count = int(value)
            if count == 0:
                continue
            parts.append(f"{self.words.cardinal(str(count))} {names[0] if count == 1 else names[1]}")
        if not parts:
            return f"{self.words.zero} {self.second_words[1]}"
        return " ".join(parts)

    # -- codes -------------------------------------------------------------------------------
    def telephone(self, rec: Telephone, ctx: SpanContext) -> str:
        groups = [self.words.digit_by_digit(g) for g in rec.groups]
        if rec.country_code:
            groups.insert(0, f"{self.plus} {self.words.digit_by_digit(rec.country_code)}")
        return ", ".join(groups)

    def version(self, rec: Version, ctx: SpanContext) -> str:
        comps = []
        for comp in rec.components:
            if len(comp) > 1 and comp[0] == "0":
                comps.append(self.words.digit_by_digit(comp))
            else:
                comps.append(self.words.cardinal(comp))
        body = f" {self.point} ".join(comps)
        return f"{rec.prefix} {body}" if rec.prefix else body

    def identifier(self, rec: Identifier, ctx: SpanContext) -> str:
        out = ""
        for part in rec.parts:
            if part.kind == "glue":
                out += part.text
                continue
            text = part.text if part.kind == "letters" else self._block(part.text)
            if out and out[-1] not in " -":
                out += " "
            out += text
        return out

    def with_suffix(self, rec: Suffixed, ctx: SpanContext) -> str:
        suffix = rec.suffix
        num = rec.value
        kind = suffix.kind
        if kind == SUFFIX_DECADE:
            base = self.words.year(num.digits) if len(num.digits) == 4 else self.words.cardinal(num.digits)
            return self._sign(num.sign) + self.words.plural_of(base)
        if kind == SUFFIX_PLURAL:
            return self._sign(num.sign) + self.words.plural_of(self._unsigned(num))
        if kind == SUFFIX_ORDINAL:
            return self._sign(num.sign) + self.words.ordinal_of(self._unsigned(num))
        if kind == SUFFIX_PERCENT:
            return f"{self._number(num)} {self.symbols.get('%', 'percent')} {suffix.chain}"
        if kind == SUFFIX_UNIT:
            unit = suffix.unit or suffix.chain
            return self.measure(Measure(num, unit, glue=suffix.glue or " "), ctx)
        if kind == SUFFIX_SCALE:
            exp = suffix.scale_exp if suffix.scale_exp is not None else 0
            return self._number(Num(num.digits, num.frac, num.sign, num.grouped, exp, suffix.chain))
        if kind == SUFFIX_COMPOUND:
            return f"{self._number(num)}-{suffix.chain}"
        if kind == SUFFIX_IDENTIFIER:
            return f"{self._block(num.digits) if num.frac is None and not num.sign else self._number(num)} {suffix.chain}"
        if kind == SUFFIX_WORD and suffix.chain == "x":
            return f"{self._number(num)} {self.symbols.get('x_after_number', 'times')}"
        return f"{self._number(num)} {suffix.chain}"

    # -- ranges ------------------------------------------------------------------------------
    def range_join(self, left: str, right: str, rec: Range, ctx: SpanContext) -> str:
        if rec.joiner == "word":
            joiner = rec.joiner_text
        elif rec.opener:
            joiner = self._connective("range_between") or "and"
        else:
            joiner = self._connective("range") or "to"
        return f"{left} {joiner} {right}"


__all__ = ["EnglishVerbalizer"]

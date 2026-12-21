"""Stage 2: scanner / SpanFinder. Turns the token list into typed spans.

One left-to-right pass. At every non-space token each class matcher is tried in the fixed
order below; the **longest** match wins and, for equal length, the class listed first. A span is
taken once; scanning resumes after it. The RANGE combinator is a separate second pass
(``ranges.py``).

Class order (design document section 1):

    ELECTRONIC > TELEPHONE > DATE > TIME > VERSION > MONEY > PERCENT, MEASURE > FRACTION-glyph
    > YEAR / ENUMERATOR / ORDINAL / DECIMAL / IDENTIFIER / CARDINAL / DIGITS (the number stage)
    > IDENTIFIER (letters first) > SYMBOL

Letters never form spans on their own (R1: acronyms and words pass through). All language
knowledge comes from the :class:`LanguageModule` tables and hooks; nothing here tests the
language code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .classes import (
    CASE_NONE,
    DOT_ENUMERATOR,
    DOT_ORDINAL,
    FRACTION_GLYPHS,
    MINUS_SIGNS,
    OPENING_PUNCT,
    PERCENT_MARKERS,
    PLUS_SIGN,
    PROSODIC_PUNCT,
    ROW_OPERATOR_TRIGGERS,
    ROW_OPERATORS,
    SUFFIX_COMPOUND,
    SUFFIX_DECADE,
    SUFFIX_IDENTIFIER,
    SUFFIX_NONE,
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
    Electronic,
    ElectronicPart,
    FractionGlyph,
    Identifier,
    IdentifierPart,
    Measure,
    Money,
    Num,
    NumberChain,
    Ordinal,
    Percent,
    Score,
    Suffix,
    Suffixed,
    Symbol,
    Telephone,
    Time,
    Version,
    Year,
)
from .lang.base import DotContext, LanguageModule, SpanContext
from .tokens import DIGIT, LETTER, PUNCT, Token, is_alnum

NBSP = " "


def right_text(text: str, tokens: list[Token], line_starts: tuple[int, ...], end: int) -> str:
    """The ``right`` context of a span ending at token index ``end``: the rest of the **input
    line**, leading spaces removed. ``""`` at the end of the input or when the next token begins
    a new input line (a line break is a boundary like the end of the text)."""
    if end >= len(tokens):
        return ""
    start = tokens[end].start
    stop = len(text)
    for ls in line_starts:
        if ls == start:
            return ""
        if ls > start:
            stop = ls
            break
    return text[start:stop].strip(" ")

# Punctuation skipped when collecting the words to the left of a span.
_LEFT_SKIP = frozenset(",;:\"“”„‘’'«»()[]{}-–—/\\ ")

# Characters that may end an electronic run without belonging to it.
_RUN_TRAILERS = frozenset(".,;:!?)\"”’'")

# Separators accepted between telephone groups.
_TEL_SEPARATORS = frozenset((" ", "-", ".", "/", "(", ")"))

# Punctuation accepted before a sign (``(-5``) besides a space or the start of the text.
_SIGN_PRECEDERS = OPENING_PUNCT


@dataclass
class Span:
    start: int          # first token index (inclusive)
    end: int            # token index after the span (exclusive)
    record: object
    ctx: SpanContext
    consumed_dot: bool = False  # the span swallowed a dot that the consumed-dot rule may restore


@dataclass(frozen=True)
class _Match:
    end: int
    record: object
    consumed_dot: bool = False


@dataclass(frozen=True)
class _NumParse:
    num: Num
    end: int
    text: str  # the number exactly as written (sign excluded)


@dataclass(frozen=True)
class _ShapeGroup:
    min_len: int
    max_len: int
    literal: tuple[str, ...]  # per position: a digit to match exactly or "d" for any


def _parse_shape(shape: str) -> list[tuple[str, object]]:
    """``"(ddd) ddd-dddd"`` -> [("sep","("),("group",...),("sep",")"),("sep"," "),...]."""
    items: list[tuple[str, object]] = []
    i = 0
    n = len(shape)
    while i < n:
        ch = shape[i]
        if ch == "d" or ch.isdigit():
            elems: list[tuple[str, bool]] = []
            while i < n and (shape[i] == "d" or shape[i].isdigit()):
                literal = shape[i]
                i += 1
                optional = i < n and shape[i] == "?"
                if optional:
                    i += 1
                elems.append((literal, optional))
            required = sum(1 for _, opt in elems if not opt)
            items.append(("group", _ShapeGroup(required, len(elems), tuple(lit for lit, _ in elems))))
        else:
            items.append(("sep", ch))
            i += 1
    return items


class SpanFinder:
    def __init__(self, lang: LanguageModule):
        self.lang = lang
        p = lang.patterns
        lx = lang.lexicon
        self.p = p
        self.lx = lx
        num = p["number"]
        self.decimal_sep: str = num["decimal_sep"]
        self.group_seps: frozenset[str] = frozenset(num["group_seps"])
        self.allow_space_group_sep: bool = bool(num.get("allow_space_group_sep", False))
        self.allow_leading_decimal: bool = bool(num.get("allow_leading_decimal_sep", False))
        self.max_bare_cardinal: int = int(num.get("max_bare_cardinal_digits", 6))
        self.max_grouped_cardinal: int = int(num.get("max_grouped_cardinal_digits", 15))
        self.dotted_min: int = int(num.get("dotted_min_components", 3))
        year = p["year"]
        self.bare_window = (int(year["bare_window"][0]), int(year["bare_window"][1]))
        self.context_window = (int(year["context_window"][0]), int(year["context_window"][1]))
        self.non_year_operators = frozenset(year.get("non_year_operators", ()))
        date = p["date"]
        self.date_order: str = date.get("order", "DMY")
        self.date_auto_swap: bool = bool(date.get("auto_swap", False))
        self.date_seps: frozenset[str] = frozenset(date.get("numeric_separators", ()))
        self.date_iso: bool = bool(date.get("iso", True))
        self.date_trailing_dot: bool = bool(date.get("day_month_trailing_dot", False))
        self.date_text_forms: frozenset[str] = frozenset(date.get("text_forms", ()))
        self.date_day_marker: str = date.get("day_marker", "none")
        self.date_day_marker_required: bool = bool(date.get("day_marker_required", False))
        self.date_of_words: frozenset[str] = frozenset(date.get("of_words", ()))
        time = p["time"]
        self.time_seps: frozenset[str] = frozenset(time.get("separators", (":",)))
        self.time_dot_with_suffix: bool = bool(time.get("dot_separator_with_suffix", False))
        self.time_suffix_words: frozenset[str] = frozenset(time.get("suffix_words", ()))
        self.ampm: dict[str, str] = dict(lx.get("ampm", {}))
        self.ampm_max_tokens = 4
        self.money_price_dash: bool = bool(p.get("money", {}).get("price_dash", False))
        self.ordinal_suffixes: frozenset[str] = frozenset(s.casefold() for s in p.get("ordinal", {}).get("suffixes", ()))
        self.enumerator_min_lines: int = int(p.get("enumerator_min_lines", 1))
        tel = p.get("telephone", {})
        self.tel_shapes = [_parse_shape(s) for s in tel.get("shapes", ())]
        self.tel_trigger_min_digits: int = int(tel.get("trigger_min_digits", 3))
        self.tel_min_digits: int = int(tel.get("min_digits", 7))
        self.allcaps_space_glue: bool = bool(p.get("identifier", {}).get("allcaps_space_glue", False))
        self.version_prefixes: frozenset[str] = frozenset(p.get("version", {}).get("prefixes", ()))
        self.schemes: tuple[str, ...] = tuple(p.get("electronic", {}).get("schemes_dropped", ()))

        self.months: list[str] = list(lx.get("months", ()))
        self.month_abbr: dict[str, int] = {}
        for key, value in lx.get("month_abbr", {}).items():
            self.month_abbr[key.rstrip(".")] = int(value)
        self.units: dict[str, object] = dict(lx.get("units", {}))
        self.units_attached_only = frozenset(lx.get("units_attached_only", ()))
        self.units_spaced_only = frozenset(lx.get("units_spaced_only", ()))
        self.unit_max_tokens = 5
        # currency surfaces: surface -> (code, kind) with kind in {symbol, word, minor}
        self.currency_surfaces: dict[str, tuple[str, str]] = {}
        self.currency_decimal_words: dict[str, frozenset[str] | None] = {}
        for code, entry in lx.get("currencies", {}).items():
            for s in entry.get("symbols", ()):
                self.currency_surfaces[s] = (code, "symbol")
            for s in entry.get("words", ()):
                self.currency_surfaces[s] = (code, "word")
            for s in entry.get("minor_words", ()):
                self.currency_surfaces[s] = (code, "minor")
            dec = entry.get("decimal_words")
            self.currency_decimal_words[code] = None if dec is None else frozenset(dec)
        self.currency_max_tokens = 3
        self.scales: dict[str, tuple[int, bool]] = {}
        for surface, entry in lx.get("scales", {}).items():
            self.scales[surface] = (int(entry["exp"]), bool(entry.get("standalone", False)))
        self.symbols: dict[str, str] = dict(lx.get("symbols", {}))
        self.non_year_left = frozenset(_fold(w) for w in lx.get("non_year_left", ()))
        self.non_year_right = frozenset(_fold(w) for w in lx.get("non_year_right", ()))
        self.digits_triggers = frozenset(_fold(w) for w in lx.get("digits_triggers_left", ()))
        self.tel_triggers = frozenset(_fold(w) for w in lx.get("telephone_triggers", ()))
        self.identifier_stoplist = frozenset(lx.get("identifier_stoplist", ()))

        # Filled per call.
        self.tokens: list[Token] = []
        self.text: str = ""
        self.line_starts: frozenset[int] = frozenset()
        self.line_start_list: tuple[int, ...] = ()
        self.n_enum_lines = 0

    # ------------------------------------------------------------------ driver

    def find(self, text: str, tokens: list[Token], line_starts: tuple[int, ...]) -> list[Span]:
        self.text = text
        self.tokens = tokens
        self.line_starts = frozenset(line_starts)
        self.line_start_list = tuple(sorted(line_starts))
        self.n_enum_lines = self._count_enum_lines()
        spans: list[Span] = []
        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i]
            if tok.kind == "space":
                i += 1
                continue
            best: _Match | None = None
            for matcher in (
                self._match_electronic,
                self._match_telephone,
                self._match_date,
                self._match_time,
                self._match_version,
                self._match_money,
                self._match_percent,
                self._match_measure,
                self._match_fraction_glyph,
                self._match_number,
                self._match_identifier_letters,
                self._match_symbol,
            ):
                m = matcher(i)
                if m is not None and (best is None or m.end > best.end):
                    best = m
            if best is None:
                i += 1
                continue
            spans.append(Span(i, best.end, best.record, self._context(i, best.end), best.consumed_dot))
            i = best.end
        return spans

    # ------------------------------------------------------------------ context helpers

    def _tok(self, i: int) -> Token | None:
        if 0 <= i < len(self.tokens):
            return self.tokens[i]
        return None

    def _is_digit(self, i: int) -> bool:
        t = self._tok(i)
        return t is not None and t.kind == DIGIT

    def _is_letter(self, i: int) -> bool:
        t = self._tok(i)
        return t is not None and t.kind == LETTER

    def _is_space(self, i: int) -> bool:
        t = self._tok(i)
        return t is not None and t.kind == "space"

    def _is_punct(self, i: int, text: str | None = None) -> bool:
        t = self._tok(i)
        return t is not None and t.kind == PUNCT and (text is None or t.text == text)

    def _is_boundary(self, i: int) -> bool:
        """True when token ``i`` does not continue an alphanumeric run (end, space, punctuation)."""
        t = self._tok(i)
        return t is None or t.kind == "space" or t.kind == PUNCT

    def _right_text(self, end: int) -> str:
        return right_text(self.text, self.tokens, self.line_start_list, end)

    def _left_words(self, start: int) -> tuple[str, ...]:
        words: list[str] = []
        k = start - 1
        while k >= 0 and len(words) < 2:
            t = self.tokens[k]
            if t.kind == "space" or t.kind == DIGIT:
                k -= 1
                continue
            if t.kind == LETTER:
                words.append(t.text)
                k -= 1
                continue
            # punctuation
            if t.text == "." and k >= 1 and self.tokens[k - 1].kind == LETTER:
                words.append(self.tokens[k - 1].text + ".")
                k -= 2
                continue
            if t.text in _LEFT_SKIP or t.text == ".":
                k -= 1
                continue
            words.append(t.text)
            k -= 1
        return tuple(words)

    def _context(self, start: int, end: int) -> SpanContext:
        return SpanContext(
            left=self._left_words(start),
            right=self._right_text(end),
            line_start=self.tokens[start].start in self.line_starts,
            n_enum_lines=self.n_enum_lines,
        )

    def _count_enum_lines(self) -> int:
        count = 0
        for i, t in enumerate(self.tokens):
            if t.kind == DIGIT and t.start in self.line_starts and self._is_punct(i + 1, "."):
                count += 1
        return count

    def _prev_nonspace(self, i: int) -> int:
        k = i - 1
        while k >= 0 and self.tokens[k].kind == "space":
            k -= 1
        return k

    def _next_nonspace(self, i: int) -> int:
        k = i
        n = len(self.tokens)
        while k < n and self.tokens[k].kind == "space":
            k += 1
        return k

    def _concat(self, i: int, count: int) -> str:
        """Text of tokens ``i .. i+count-1`` (spaces included)."""
        return "".join(t.text for t in self.tokens[i:i + count])

    def _match_surface(self, i: int, surfaces, max_tokens: int, allow_space: bool = False) -> tuple[str, int] | None:
        """Longest surface from ``surfaces`` spelled by consecutive tokens starting at ``i``.
        Returns ``(surface, end)`` or None."""
        best: tuple[str, int] | None = None
        text = ""
        n = len(self.tokens)
        for k in range(i, min(n, i + max_tokens)):
            t = self.tokens[k]
            if t.kind == "space" and not allow_space:
                break
            text += t.text
            if text in surfaces:
                best = (text, k + 1)
        return best

    # ------------------------------------------------------------------ sign and number parsing

    def _parse_sign(self, i: int) -> tuple[str, int]:
        """A sign token directly before a digit/currency symbol, preceded by a space, the start
        of the text or an opening bracket/quote. Returns ``(sign, next_index)``."""
        t = self._tok(i)
        if t is None or t.kind != PUNCT:
            return "", i
        if t.text not in MINUS_SIGNS and t.text != PLUS_SIGN:
            return "", i
        nxt = self._tok(i + 1)
        if nxt is None or nxt.kind == "space":
            return "", i
        if nxt.kind != DIGIT and not self._is_currency_symbol_at(i + 1):
            return "", i
        if t.text != "−":
            prev = self._tok(i - 1)
            if prev is not None and not (prev.kind == "space" or (prev.kind == PUNCT and prev.text in _SIGN_PRECEDERS)):
                return "", i
        return ("-" if t.text in MINUS_SIGNS else "+"), i + 1

    def _is_currency_symbol_at(self, i: int) -> bool:
        return self._currency_at(i, prefix=True) is not None

    def _parse_number(self, i: int) -> _NumParse | None:
        """Digits with optional valid group separators and an optional decimal part, all
        attached. The sign is handled by the caller."""
        if not self._is_digit(i):
            return None
        head = self.tokens[i].text
        j = i + 1
        digits = head
        grouped = False
        if len(head) <= 3:
            k = j
            groups: list[str] = []
            while self._is_group_sep(k) and self._is_digit(k + 1) and len(self.tokens[k + 1].text) == 3:
                groups.append(self.tokens[k + 1].text)
                k += 2
            if groups:
                # a group separator followed by more digits would make the grouping invalid
                tail_sep = self._is_group_sep(k) and self._is_digit(k + 1)
                if not tail_sep:
                    digits = head + "".join(groups)
                    grouped = True
                    j = k
        frac: str | None = None
        if self._is_punct(j, self.decimal_sep) and self._is_digit(j + 1):
            # a second decimal separator right after would make it a dotted/version form
            if not (self._is_punct(j + 2, self.decimal_sep) and self._is_digit(j + 3)):
                frac = self.tokens[j + 1].text
                j += 2
        text = self._concat(i, j - i)
        return _NumParse(Num(digits=digits, frac=frac, grouped=grouped), j, text)

    def _is_group_sep(self, k: int) -> bool:
        """Token ``k`` separates digit groups: a configured separator character, or (data flag
        ``allow_space_group_sep``) a single space whose next token is a three-digit run that
        does not start a new input line and is not followed by a decimal part."""
        t = self._tok(k)
        if t is None:
            return False
        if t.kind == PUNCT and t.text in self.group_seps:
            return True
        if self.allow_space_group_sep and t.kind == "space" and self._is_digit(k + 1) and len(self.tokens[k + 1].text) == 3:
            if self.tokens[k + 1].start in self.line_starts:
                return False
            after = self._tok(k + 2)
            if after is not None and after.kind == PUNCT and after.text == self.decimal_sep and self._is_digit(k + 3):
                return False
            return True
        return False

    # ------------------------------------------------------------------ ELECTRONIC

    def _match_electronic(self, i: int) -> _Match | None:
        t = self.tokens[i]
        prev = self._tok(i - 1)
        if prev is not None and not (prev.kind == "space" or (prev.kind == PUNCT and prev.text in OPENING_PUNCT)):
            return None
        if t.kind == "space":
            return None
        # the run of non-space tokens
        end = i
        n = len(self.tokens)
        while end < n and self.tokens[end].kind != "space":
            end += 1
        # trim trailing prosodic punctuation
        while end > i and self.tokens[end - 1].kind == PUNCT and self.tokens[end - 1].text in _RUN_TRAILERS:
            end -= 1
        if end - i < 2:
            return None
        run = self.tokens[i:end]
        has_at = False
        has_scheme = False
        starts_www = False
        for k, rt in enumerate(run):
            # ``www.`` at the start of the run, or right after a digit run (``3www.example.com``)
            if rt.kind == LETTER and rt.text.lower() == "www" and k + 2 < len(run) and run[k + 1].text == "." \
                    and run[k + 2].kind == LETTER and (k == 0 or run[k - 1].kind == DIGIT):
                starts_www = True
            if rt.kind == PUNCT and rt.text == "@" and 0 < k < len(run) - 1 and run[k - 1].kind != PUNCT and run[k + 1].kind != PUNCT:
                has_at = True
            if rt.kind == PUNCT and rt.text == "@" and k == 0 and len(run) > 1 and run[1].kind == LETTER:
                has_at = True
            if rt.kind == PUNCT and rt.text == ":" and k + 2 < len(run) and run[k + 1].text == "/" and run[k + 2].text == "/" and k > 0 and run[k - 1].kind in (LETTER, DIGIT):
                has_scheme = True
        if not (has_at or has_scheme or starts_www):
            return None
        run_text = "".join(rt.text for rt in run)
        start = i
        for scheme in self.schemes:
            if run_text.startswith(scheme):
                consumed = 0
                k = i
                while consumed < len(scheme) and k < end:
                    consumed += len(self.tokens[k].text)
                    k += 1
                start = k
                break
        if start >= end:
            return None
        # drop a trailing slash
        stop = end
        if self.tokens[stop - 1].kind == PUNCT and self.tokens[stop - 1].text == "/":
            stop -= 1
        parts = []
        for rt in self.tokens[start:stop]:
            kind = "word" if rt.kind == LETTER else "digits" if rt.kind == DIGIT else "punct"
            parts.append(ElectronicPart(kind, rt.text))
        return _Match(end, Electronic(tuple(parts), self._concat(start, stop - start)))

    # ------------------------------------------------------------------ TELEPHONE

    def _match_telephone(self, i: int) -> _Match | None:
        best: _Match | None = None
        for candidate in (self._tel_plus(i), self._tel_shapes(i), self._tel_leading_zero(i), self._tel_trigger(i)):
            if candidate is not None and (best is None or candidate.end > best.end):
                best = candidate
        return best

    def _collect_groups(self, i: int, max_groups: int = 8) -> tuple[list[str], list[str], int]:
        """Digit groups starting at token ``i`` separated by single telephone separators (a
        space, ``-``, ``.``, ``/``) or written as ``(0)``. Returns (groups, separators, end)."""
        groups: list[str] = []
        seps: list[str] = []
        k = i
        end = i
        n = len(self.tokens)
        while k < n and len(groups) < max_groups:
            if self._is_punct(k, "(") and self._is_digit(k + 1) and self._is_punct(k + 2, ")"):
                group_end = k + 3
                group = self.tokens[k + 1].text
            elif self._is_digit(k):
                group_end = k + 1
                group = self.tokens[k].text
            else:
                break
            if not self._is_boundary(group_end):
                break
            groups.append(group)
            end = group_end
            # separator + another group?
            sep = self._tok(group_end)
            if sep is not None and sep.text in _TEL_SEPARATORS and sep.text not in "()" \
                    and (self._is_digit(group_end + 1) or (self._is_punct(group_end + 1, "(") and self._is_digit(group_end + 2))):
                seps.append(sep.text)
                k = group_end + 1
            else:
                break
        if len(seps) >= len(groups) and groups:
            seps = seps[:len(groups) - 1]
        return groups, seps, end

    def _tel_plus(self, i: int) -> _Match | None:
        if not self._is_punct(i, "+") or not self._is_digit(i + 1):
            return None
        cc = self.tokens[i + 1].text
        if len(cc) > 3:
            return None
        k = i + 2
        if not (self._is_space(k) or (self._is_punct(k) and self.tokens[k].text in _TEL_SEPARATORS)):
            return None
        groups, seps, end = self._collect_groups(k + 1)
        if sum(len(g) for g in groups) < self.tel_min_digits:
            return None
        return _Match(end, Telephone(tuple(groups), cc, tuple(seps)))

    def _tel_leading_zero(self, i: int) -> _Match | None:
        if not self._is_digit(i):
            return None
        first = self.tokens[i].text
        if not (first.startswith("0") and len(first) >= 3):
            return None
        groups, seps, end = self._collect_groups(i)
        if len(groups) < 2 or sum(len(g) for g in groups) < self.tel_min_digits:
            return None
        return _Match(end, Telephone(tuple(groups), "", tuple(seps)))

    def _tel_trigger(self, i: int) -> _Match | None:
        if not self._is_digit(i):
            return None
        if not self._has_left_trigger(i, self.tel_triggers, 2):
            return None
        groups, seps, end = self._collect_groups(i)
        if not groups or sum(len(g) for g in groups) < self.tel_trigger_min_digits:
            return None
        if len(groups) == 1 and len(groups[0]) < self.tel_trigger_min_digits:
            return None
        return _Match(end, Telephone(tuple(groups), "", tuple(seps)))

    def _has_left_trigger(self, i: int, triggers: frozenset[str], max_words: int) -> bool:
        if not triggers:
            return False
        words = 0
        k = i - 1
        while k >= 0 and words < max_words:
            t = self.tokens[k]
            if t.kind == "space" or (t.kind == PUNCT and t.text in ".:,;-–\"“”„'()"):
                k -= 1
                continue
            if t.kind == LETTER:
                if _fold(t.text) in triggers:
                    return True
                words += 1
                k -= 1
                continue
            return False
        return False

    def _tel_shapes(self, i: int) -> _Match | None:
        if not (self._is_digit(i) or self._is_punct(i, "(")):
            return None
        best: _Match | None = None
        for shape in self.tel_shapes:
            m = self._match_one_shape(i, shape)
            if m is not None and (best is None or m.end > best.end):
                best = m
        return best

    def _match_one_shape(self, i: int, shape: list[tuple[str, object]]) -> _Match | None:
        k = i
        groups: list[str] = []
        seps: list[str] = []
        for kind, item in shape:
            t = self._tok(k)
            if t is None:
                return None
            if kind == "sep":
                if t.text != item:
                    return None
                if item not in "()" and groups:
                    seps.append(item)
                k += 1
            else:
                g: _ShapeGroup = item  # type: ignore[assignment]
                if t.kind != DIGIT or not (g.min_len <= len(t.text) <= g.max_len):
                    return None
                for pos, lit in enumerate(g.literal[:len(t.text)]):
                    if lit != "d" and t.text[pos] != lit:
                        return None
                groups.append(t.text)
                k += 1
        if not self._is_boundary(k) or (self._is_punct(k) and self.tokens[k].text in "-/" and self._is_digit(k + 1)):
            return None
        return _Match(k, Telephone(tuple(groups), "", tuple(seps[:max(0, len(groups) - 1)])))

    # ------------------------------------------------------------------ DATE

    def _month_at(self, i: int) -> tuple[int, int, str] | None:
        """Month name or abbreviation at token ``i``. Returns (month, end, text_as_written)."""
        t = self._tok(i)
        if t is None or t.kind != LETTER:
            return None
        if t.text in self.months:
            return self.months.index(t.text) + 1, i + 1, t.text
        if t.text in self.month_abbr:
            if self._is_punct(i + 1, "."):
                return self.month_abbr[t.text], i + 2, t.text + "."
            return self.month_abbr[t.text], i + 1, t.text
        return None

    def _match_date(self, i: int) -> _Match | None:
        best: _Match | None = None
        for candidate in (self._date_numeric(i), self._date_trailing_dot(i), self._date_month_first(i), self._date_day_first(i)):
            if candidate is not None and (best is None or candidate.end > best.end):
                best = candidate
        return best

    @staticmethod
    def _valid_dm(day: str, month: str) -> bool:
        d = int(day)
        m = int(month)
        return 1 <= d <= 31 and 1 <= m <= 12

    def _date_numeric(self, i: int) -> _Match | None:
        if not self._is_digit(i):
            return None
        a = self.tokens[i].text
        if not (self._is_punct(i + 1) and self._is_digit(i + 2) and self._is_punct(i + 3) and self._is_digit(i + 4)):
            return None
        sep = self.tokens[i + 1].text
        if self.tokens[i + 3].text != sep:
            return None
        b = self.tokens[i + 2].text
        c = self.tokens[i + 4].text
        end = i + 5
        # a fourth component means a dotted/version form, not a date
        if self._is_punct(end, sep) and self._is_digit(end + 1):
            return None
        if not self._is_boundary(end):
            return None
        if self.date_iso and sep == "-" and len(a) == 4 and len(b) <= 2 and len(c) <= 2:
            if self._valid_dm(c, b):
                return _Match(end, Date(day=c, month=int(b), year=a, form="numeric"))
            return None
        if sep not in self.date_seps:
            return None
        if len(a) > 2 or len(b) > 2 or len(c) not in (2, 4):
            return None
        first, second = (a, b)
        if self.date_order == "MDY":
            month, day = first, second
            if self.date_auto_swap and int(first) > 12 and int(second) <= 12:
                month, day = second, first
        else:
            day, month = first, second
            if self.date_auto_swap and int(second) > 12 and int(first) <= 12:
                day, month = second, first
        if not self._valid_dm(day, month):
            return None
        return _Match(end, Date(day=day, month=int(month), year=c, form="numeric", case=self.lang.hooks.case_hint(self._left_words(i))))

    def _date_trailing_dot(self, i: int) -> _Match | None:
        """``dd.mm.`` with the trailing dot (data flag)."""
        if not self.date_trailing_dot or not self._is_digit(i):
            return None
        if not (self._is_punct(i + 1, ".") and self._is_digit(i + 2) and self._is_punct(i + 3, ".")):
            return None
        a, b = self.tokens[i].text, self.tokens[i + 2].text
        if len(a) > 2 or len(b) > 2 or not self._valid_dm(a, b):
            return None
        end = i + 4
        nxt = self._next_nonspace(end)
        t = self._tok(nxt)
        if t is not None:
            if t.kind == DIGIT:
                return None
            if t.kind == LETTER and t.text in self.time_suffix_words:
                return None
            if self._match_surface(nxt, self.currency_surfaces, self.currency_max_tokens) is not None:
                return None
        return _Match(end, Date(day=a, month=int(b), year=None, form="numeric", case=self.lang.hooks.case_hint(self._left_words(i)), day_suffix="."), consumed_dot=True)

    def _year_after(self, k: int, allow_comma: bool) -> tuple[str, int] | None:
        """Optional ``[,] YYYY`` after a text date. Returns (year, end) or None."""
        j = k
        if allow_comma and self._is_punct(j, ","):
            j += 1
        if not self._is_space(j):
            return None
        j += 1
        if not self._is_digit(j):
            return None
        y = self.tokens[j].text
        if len(y) != 4 or not (self.context_window[0] <= int(y) <= self.context_window[1]):
            return None
        if not self._is_boundary(j + 1) or (self._is_punct(j + 1) and self.tokens[j + 1].text in (self.decimal_sep, ":", "/") and self._is_digit(j + 2)):
            return None
        return y, j + 1

    def _day_at(self, k: int) -> tuple[str, str, int] | None:
        """A day number (1-31, at most two digits) with its optional attached marker.
        Returns (day, marker, end)."""
        if not self._is_digit(k):
            return None
        d = self.tokens[k].text
        if len(d) > 2 or not (1 <= int(d) <= 31):
            return None
        end = k + 1
        marker = ""
        if self._is_letter(end) and self.tokens[end].text.casefold() in self.ordinal_suffixes and self.ordinal_suffixes:
            marker = self.tokens[end].text
            end += 1
        return d, marker, end

    def _date_month_first(self, i: int) -> _Match | None:
        if "month_day" not in self.date_text_forms:
            return None
        month = self._month_at(i)
        if month is None:
            return None
        m, k, m_text = month
        if not self._is_space(k):
            return None
        day = self._day_at(k + 1)
        if day is None:
            return None
        d, marker, end = day
        if not self._is_boundary(end):
            return None
        # ``March 3.5`` / ``May 12:30`` / ``3/4``: not a day
        if self._is_punct(end) and self.tokens[end].text in (".", ":", "/", "-", ",", self.decimal_sep) and self._is_digit(end + 1):
            return None
        year = None
        ya = self._year_after(end, allow_comma=True)
        if ya is not None:
            year, end = ya
        return _Match(end, Date(day=d, month=m, year=year, form="month_day", case=self.lang.hooks.case_hint(self._left_words(i)), month_text=m_text, day_suffix=marker))

    def _date_day_first(self, i: int) -> _Match | None:
        if "day_month" not in self.date_text_forms:
            return None
        day = self._day_at(i)
        if day is None:
            return None
        d, marker, k = day
        if self.date_day_marker == "dot":
            if not self._is_punct(k, "."):
                return None
            marker = "."
            k += 1
        elif self.date_day_marker == "ordinal_suffix":
            if self.date_day_marker_required and not marker:
                return None
        elif marker:
            return None
        if not self._is_space(k):
            return None
        k += 1
        form = "day_month"
        if self._is_letter(k) and self.tokens[k].text in self.date_of_words and self._is_space(k + 1) and "day_of_month" in self.date_text_forms:
            form = "day_of_month"
            k += 2
        month = self._month_at(k)
        if month is None:
            return None
        m, end, m_text = month
        if not self._is_boundary(end):
            return None
        year = None
        ya = self._year_after(end, allow_comma=False)
        if ya is not None:
            year, end = ya
        return _Match(end, Date(day=d, month=m, year=year, form=form, case=self.lang.hooks.case_hint(self._left_words(i)), month_text=m_text, day_suffix=marker))

    # ------------------------------------------------------------------ TIME

    def _ampm_at(self, k: int) -> tuple[str, str, int] | None:
        """``am``/``p.m.``... spelled by tokens from ``k``. Returns (normalized, surface, end)."""
        if not self.ampm:
            return None
        m = self._match_surface(k, self.ampm, self.ampm_max_tokens)
        if m is None:
            return None
        surface, end = m
        if not self._is_boundary(end):
            return None
        value = self.ampm[surface]
        normalized = "pm" if "p" in surface.lower() else "am"
        _ = value
        return normalized, surface, end

    def _time_suffix(self, k: int) -> tuple[str, str, int, bool] | None:
        """Optional am/pm or suffix word after a time core ending at ``k``.
        Returns (ampm, suffix_text, end, consumed_dot)."""
        j = k
        if self._is_space(j):
            j += 1
        am = self._ampm_at(j)
        if am is not None:
            normalized, surface, end = am
            return normalized, surface, end, surface.endswith(".")
        if self._is_letter(j) and self.tokens[j].text in self.time_suffix_words and self._is_boundary(j + 1):
            return "", self.tokens[j].text, j + 1, False
        return None

    @staticmethod
    def _valid_hour(h: str, minute: str | None) -> bool:
        if len(h) > 2:
            return False
        hv = int(h)
        if hv > 24:
            return False
        if hv == 24 and minute is not None and int(minute) != 0:
            return False
        return True

    def _match_time(self, i: int) -> _Match | None:
        if not self._is_digit(i):
            return None
        h = self.tokens[i].text
        # h:mm[:ss]
        if self._is_punct(i + 1) and self.tokens[i + 1].text in self.time_seps and self._is_digit(i + 2):
            sep = self.tokens[i + 1].text
            mm = self.tokens[i + 2].text
            if self._is_punct(i + 3, sep) and self._is_digit(i + 4) and self._is_boundary(i + 5):
                ss = self.tokens[i + 4].text
                if len(mm) == 2 and len(ss) == 2 and int(mm) <= 59 and int(ss) <= 59 and len(h) <= 3:
                    return _Match(i + 5, Time(hour=h, minute=mm, second=ss, duration=True))
                return None
            if not self._is_boundary(i + 3):
                return None
            if len(mm) == 2 and int(mm) <= 59 and self._valid_hour(h, mm):
                end = i + 3
                suffix = self._time_suffix(end)
                if suffix is not None:
                    ampm, s_text, end, dot = suffix
                    return _Match(end, Time(hour=h, minute=mm, ampm=ampm, suffix_consumed=True, suffix_text=s_text), consumed_dot=dot)
                return _Match(end, Time(hour=h, minute=mm))
            if len(h) <= 3 and len(mm) <= 3:
                return _Match(i + 3, Score(h, mm))
            return None
        # h.mm + suffix word
        if self.time_dot_with_suffix and self._is_punct(i + 1, ".") and self._is_digit(i + 2) and self._is_boundary(i + 3):
            mm = self.tokens[i + 2].text
            if len(mm) == 2 and int(mm) <= 59 and self._valid_hour(h, mm):
                j = i + 3
                if self._is_space(j):
                    j += 1
                if self._is_letter(j) and self.tokens[j].text in self.time_suffix_words and self._is_boundary(j + 1):
                    return _Match(j + 1, Time(hour=h, minute=mm, suffix_consumed=True, suffix_text=self.tokens[j].text))
        # h + am/pm or h + suffix word
        if self._valid_hour(h, None) and not self._is_digit(i + 1):
            suffix = self._time_suffix(i + 1)
            if suffix is not None:
                ampm, s_text, end, dot = suffix
                return _Match(end, Time(hour=h, ampm=ampm, suffix_consumed=True, suffix_text=s_text), consumed_dot=dot)
        return None

    # ------------------------------------------------------------------ VERSION / dotted

    def _match_version(self, i: int) -> _Match | None:
        prefix = ""
        k = i
        if self._is_letter(i) and self.tokens[i].text in self.version_prefixes and self._is_digit(i + 1):
            prefix = self.tokens[i].text
            k = i + 1
        if not self._is_digit(k):
            return None
        comps = [self.tokens[k].text]
        j = k + 1
        while self._is_punct(j, ".") and self._is_digit(j + 1):
            comps.append(self.tokens[j + 1].text)
            j += 2
        if not self._is_boundary(j):
            return None
        if prefix:
            if len(comps) >= 1:
                return _Match(j, Version(tuple(comps), prefix))
            return None
        if len(comps) < self.dotted_min:
            return None
        if "." in self.group_seps and len(comps[0]) <= 3 and all(len(c) == 3 for c in comps[1:]):
            return None  # a valid thousands grouping
        if "." == self.decimal_sep and len(comps) == 2:
            return None  # plain decimal
        return _Match(j, Version(tuple(comps)))

    # ------------------------------------------------------------------ MONEY

    def _scale_at(self, k: int, attached: bool) -> tuple[int, str, int] | None:
        """Scale abbreviation/word at ``k``. Returns (exp, surface, end)."""
        if not self.scales:
            return None
        m = self._match_surface(k, self.scales, 3)
        if m is None:
            return None
        surface, end = m
        if not self._is_boundary(end):
            return None
        return self.scales[surface][0], surface, end

    def _currency_at(self, k: int, prefix: bool = False) -> tuple[str, str, str, int] | None:
        """Currency surface at ``k``. Returns (code, kind, surface, end). A prefix symbol may
        be glued to the digits (``$5``); any other surface must end at a boundary."""
        m = self._match_surface(k, self.currency_surfaces, self.currency_max_tokens)
        if m is None:
            return None
        surface, end = m
        code, kind = self.currency_surfaces[surface]
        if prefix:
            if kind != "symbol":
                return None
            if not (self._is_boundary(end) or self._is_digit(end)):
                return None
            # a code (letters) must not be glued to the digits: ``EUR5`` is not money here
            if self._is_digit(end) and self._is_letter(end - 1):
                return None
        elif not self._is_boundary(end):
            return None
        return code, kind, surface, end

    def _match_money(self, i: int) -> _Match | None:
        sign, k = self._parse_sign(i)
        best: _Match | None = None
        for candidate in (self._money_prefix(k, sign), self._money_suffix(k, sign)):
            if candidate is not None and (best is None or candidate.end > best.end):
                best = candidate
        return best

    def _money_prefix(self, k: int, sign: str) -> _Match | None:
        cur = self._currency_at(k, prefix=True)
        if cur is None:
            return None
        code, _, surface, j = cur
        if self._is_space(j):
            j += 1
        inner_sign, j2 = self._parse_sign(j) if not sign else ("", j)
        if inner_sign:
            sign = inner_sign
            j = j2
        parsed = self._parse_number(j)
        if parsed is None:
            return None
        num = parsed.num
        end = parsed.end
        exp, scale_text, end = self._optional_scale(end)
        if exp is not None:
            num = replace(num, scale_exp=exp, scale_text=scale_text)
        # a redundant currency word after the amount (``$5 dollars``)
        if self._is_space(end):
            word = self._currency_at(end + 1)
            if word is not None and word[0] == code and word[1] in ("word", "minor"):
                end = word[3]
        num = replace(num, sign=sign)
        return _Match(end, Money(value=num, currency=code, position="prefix", marker=surface, case=self.lang.hooks.case_hint(self._left_words(k))))

    def _optional_scale(self, end: int) -> tuple[int | None, str, int]:
        """Attached (``$5k``) or spaced (``$4 million``, ``1 Mio.``) scale after a number."""
        sc = self._scale_at(end, attached=True)
        if sc is not None and self._is_letter(end):
            return sc[0], sc[1], sc[2]
        if self._is_space(end):
            sc = self._scale_at(end + 1, attached=False)
            if sc is not None:
                return sc[0], sc[1], sc[2]
        return None, "", end

    def _money_suffix(self, k: int, sign: str) -> _Match | None:
        parsed = self._parse_number(k)
        if parsed is None:
            return None
        num = replace(parsed.num, sign=sign)
        end = parsed.end
        dot_consumed = False
        # ``5,- €`` price dash
        if self.money_price_dash and num.frac is None and self._is_punct(end, self.decimal_sep) \
                and self._is_punct(end + 1) and self.tokens[end + 1].text in ("-", "–", "—"):
            end += 2
        exp, scale_text, end2 = self._optional_scale(end)
        if exp is not None:
            num = replace(num, scale_exp=exp, scale_text=scale_text)
            dot_consumed = scale_text.endswith(".")
            end = end2
        j = end
        if self._is_space(j):
            j += 1
        cur = self._currency_at(j)
        if cur is None:
            if exp is not None and self.scales[scale_text][1]:
                record = Decimal(num) if num.frac is not None else Cardinal(num)
                return _Match(end, record, consumed_dot=dot_consumed)
            return None
        code, kind, surface, cend = cur
        if num.frac is not None and kind in ("word", "minor"):
            allowed = self.currency_decimal_words.get(code)
            if allowed is not None and surface not in allowed:
                return None
        return _Match(cend, Money(value=num, currency=code, position="suffix", marker=surface, minor_only=(kind == "minor"), case=self.lang.hooks.case_hint(self._left_words(k))))

    # ------------------------------------------------------------------ PERCENT

    def _match_percent(self, i: int) -> _Match | None:
        sign, k = self._parse_sign(i)
        parsed = self._parse_number(k)
        if parsed is None:
            return None
        j = parsed.end
        spaced = False
        if self._is_space(j):
            j += 1
            spaced = True
        if not (self._is_punct(j) and self.tokens[j].text in PERCENT_MARKERS):
            return None
        marker = self.tokens[j].text
        num = replace(parsed.num, sign=sign)
        end = j + 1
        if not spaced and self._is_letter(end):
            chain, chain_end = self._letter_chain(end)
            suffix = self.lang.hooks.attached_suffix(parsed.text, marker, chain)
            if suffix.kind == SUFFIX_PERCENT:
                return _Match(chain_end, Suffixed(num, suffix))
            return None
        if not self._is_boundary(end):
            return None
        return _Match(end, Percent(num, marker))

    # ------------------------------------------------------------------ MEASURE

    def _unit_at(self, k: int) -> tuple[str, int] | None:
        """Longest unit key spelled by tokens from ``k`` (spaces inside keys allowed)."""
        m = self._match_surface(k, self.units, self.unit_max_tokens, allow_space=True)
        if m is None:
            return None
        unit, end = m
        if self._is_letter(end) or self._is_digit(end):
            return None
        return unit, end

    def _match_measure(self, i: int) -> _Match | None:
        sign, k = self._parse_sign(i)
        parsed = self._parse_number(k)
        if parsed is None:
            return None
        num = replace(parsed.num, sign=sign)
        j = parsed.end
        best: _Match | None = None
        # attached unit
        if not self._is_space(j):
            u = self._unit_at(j)
            if u is not None and u[0] not in self.units_spaced_only:
                best = _Match(u[1], Measure(num, u[0], glue="", case=self.lang.hooks.case_hint(self._left_words(k))), consumed_dot=u[0].endswith("."))
        elif self._is_space(j):
            u = self._unit_at(j + 1)
            if u is not None and u[0] not in self.units_attached_only:
                best = _Match(u[1], Measure(num, u[0], glue=" ", case=self.lang.hooks.case_hint(self._left_words(k))), consumed_dot=u[0].endswith("."))
        return best

    # ------------------------------------------------------------------ FRACTION glyphs

    def _match_fraction_glyph(self, i: int) -> _Match | None:
        if self._is_punct(i) and self.tokens[i].text in FRACTION_GLYPHS:
            return _Match(i + 1, FractionGlyph(self.tokens[i].text))
        return None

    # ------------------------------------------------------------------ number stage

    def _letter_chain(self, k: int) -> tuple[str, int]:
        """Letters at ``k`` followed by any ``-letters``/``-digits`` continuation."""
        text = self.tokens[k].text
        end = k + 1
        while self._is_punct(end, "-") and (self._is_letter(end + 1) or self._is_digit(end + 1)):
            text += "-" + self.tokens[end + 1].text
            end += 2
        return text, end

    def _match_number(self, i: int) -> _Match | None:
        apostrophe = False
        start = i
        if self._is_punct(i, "'") and self._is_digit(i + 1) and len(self.tokens[i + 1].text) == 2 and self._is_letter(i + 2):
            prev = self._tok(i - 1)
            if prev is None or prev.kind == "space" or (prev.kind == PUNCT and prev.text in OPENING_PUNCT):
                apostrophe = True
                i += 1
        if self._is_punct(i, self.decimal_sep) and self.allow_leading_decimal and self._is_digit(i + 1):
            prev = self._tok(i - 1)
            if prev is None or prev.kind == "space" or (prev.kind == PUNCT and prev.text in OPENING_PUNCT):
                if self._is_boundary(i + 2) and not (self._is_punct(i + 2, self.decimal_sep) and self._is_digit(i + 3)):
                    return _Match(i + 2, Decimal(Num(digits="", frac=self.tokens[i + 1].text)))
        sign, k = self._parse_sign(i)
        parsed = self._parse_number(k)
        if parsed is None:
            return None
        num = replace(parsed.num, sign=sign)
        j = parsed.end
        left = self._left_words(start)

        # hyphen chain of three or more plain numbers
        if num.frac is None and not num.grouped and not sign:
            members = [num.digits]
            e = j
            while self._is_punct(e, "-") and self._is_digit(e + 1):
                members.append(self.tokens[e + 1].text)
                e += 2
            if len(members) >= 3 and self._is_boundary(e):
                return _Match(e, NumberChain(tuple(members)))

        # fraction glyph glued to the number: 2 1/2 written as a glyph
        if self._is_punct(j) and self.tokens[j].text in FRACTION_GLYPHS:
            return _Match(j + 1, FractionGlyph(self.tokens[j].text, whole=num))

        # attached letters (glue "") and hyphen chains (glue "-")
        if self._is_letter(j):
            if apostrophe:
                return self._suffix_match(start, k, parsed, num, "", j, left, apostrophe=True)
            # ``4x4`` / ``1920x1080``: x between digits is an operator
            if self.tokens[j].text == "x" and self._is_digit(j + 1) and num.frac is None:
                return _Match(j, Cardinal(num, forced=True))
            if self.tokens[j].text.casefold() in self.ordinal_suffixes and self._is_boundary(j + 1) and num.frac is None:
                return _Match(j + 1, Ordinal(num, case=self.lang.hooks.case_hint(left), suffix=self.tokens[j].text))
            return self._suffix_match(start, k, parsed, num, "", j, left)
        if apostrophe:
            return None
        if self._is_punct(j, "-") and self._is_letter(j + 1):
            m = self._suffix_match(start, k, parsed, num, "-", j + 1, left)
            if m is not None:
                return m

        # trailing dot: ordinal marker, enumerator or sentence end
        if num.frac is None and self._is_punct(j, ".") and not self._is_digit(j + 1):
            right = self._right_text(j + 1)
            if not (right[:1].isdigit()):
                dot_ctx = DotContext(self.tokens[k].start in self.line_starts, self.n_enum_lines, self.enumerator_min_lines)
                decision = self.lang.hooks.dot_after_number(left, right, dot_ctx)
                if decision == DOT_ORDINAL:
                    return _Match(j + 1, Ordinal(num, case=self.lang.hooks.case_hint(left), suffix="."), consumed_dot=True)
                if decision == DOT_ENUMERATOR:
                    return _Match(j, Cardinal(num, one_form=self._one_form(num, j), forced=True))

        return _Match(j, self._classify_bare(num, k, j, left))

    def _one_form(self, num: Num, end: int) -> str:
        if num.is_one():
            return self.lang.hooks.one_form(self._right_text(end))
        return ""

    def _classify_bare(self, num: Num, k: int, end: int, left: tuple[str, ...]):
        """A number with nothing attached: DIGITS / DECIMAL / YEAR / CARDINAL."""
        digits = num.digits
        if num.frac is not None:
            return Decimal(num)
        if self._has_left_trigger(k, self.digits_triggers, 1):
            return Digits(digits)
        if len(digits) >= 2 and digits.startswith("0") and not num.grouped:
            return Digits(digits)
        if not num.grouped and len(digits) > self.max_bare_cardinal:
            return Digits(digits)
        if num.grouped and len(digits) > self.max_grouped_cardinal:
            return Digits(digits)
        if len(digits) == 4 and not num.grouped and not num.sign:
            value = int(digits)
            if self._non_year_signal(k, end, left):
                return Cardinal(num, forced=True)
            if self.bare_window[0] <= value <= self.bare_window[1]:
                return Year(num)
            if self.context_window[0] <= value <= self.context_window[1]:
                if self.lang.hooks.year_context(left, self._right_text(end)):
                    return Year(num)
        return Cardinal(num, one_form=self._one_form(num, end))

    def _non_year_signal(self, k: int, end: int, left: tuple[str, ...]) -> bool:
        for w in left[:1]:
            if _fold(w) in self.non_year_left or _fold(w.rstrip(".")) in self.non_year_left:
                return True
        prev = self._prev_nonspace(k)
        if prev >= 0 and self.tokens[prev].text in self.non_year_operators:
            return True
        nxt = self._next_nonspace(end)
        t = self._tok(nxt)
        if t is not None:
            if t.text in self.non_year_operators:
                return True
            if t.kind == LETTER and _fold(t.text) in self.non_year_right:
                return True
            if t.kind == PUNCT and t.text in self.non_year_right:
                return True
        return False

    def _suffix_match(self, start: int, k: int, parsed: _NumParse, num: Num, glue: str, chain_start: int,
                      left: tuple[str, ...], apostrophe: bool = False) -> _Match | None:
        chain, chain_end = self._letter_chain(chain_start)
        number_text = ("'" if apostrophe else "") + parsed.text
        suffix = self.lang.hooks.attached_suffix(number_text, glue, chain)
        kind = suffix.kind
        if kind == SUFFIX_NONE:
            if apostrophe:
                return None
            if glue == "-":
                return None
            return _Match(parsed.end, self._classify_bare(num, k, parsed.end, left))
        if kind == SUFFIX_UNIT:
            unit = suffix.unit or chain
            if unit in self.units:
                return _Match(chain_end, Measure(num, unit, glue=glue, case=self.lang.hooks.case_hint(left)))
            return _Match(chain_end, Suffixed(num, suffix, apostrophe))
        if kind == SUFFIX_ORDINAL:
            return _Match(chain_end, Ordinal(num, case=self.lang.hooks.case_hint(left), suffix=chain))
        if kind == SUFFIX_SCALE:
            exp = suffix.scale_exp if suffix.scale_exp is not None else self.scales.get(chain, (0, False))[0]
            scaled = replace(num, scale_exp=exp, scale_text=chain)
            return _Match(chain_end, Decimal(scaled) if num.frac is not None else Cardinal(scaled))
        if kind == SUFFIX_IDENTIFIER:
            if num.frac is not None or num.grouped or num.sign or apostrophe:
                # only a plain digit run can be the numeric part of an identifier
                return _Match(parsed.end, self._classify_bare(num, k, parsed.end, left))
            parts = [IdentifierPart("digits", parsed.text)]
            parts.extend(self._chain_parts(chain_start, chain_end, glue))
            return _Match(chain_end, Identifier(tuple(parts)))
        if kind in (SUFFIX_DECADE, SUFFIX_PLURAL, SUFFIX_PERCENT, SUFFIX_WORD, SUFFIX_COMPOUND):
            return _Match(chain_end, Suffixed(num, suffix, apostrophe))
        return None

    def _chain_parts(self, chain_start: int, chain_end: int, glue: str) -> list[IdentifierPart]:
        parts: list[IdentifierPart] = []
        if glue:
            parts.append(IdentifierPart("glue", glue))
        for t in self.tokens[chain_start:chain_end]:
            if t.kind == LETTER:
                parts.append(IdentifierPart("letters", t.text))
            elif t.kind == DIGIT:
                parts.append(IdentifierPart("digits", t.text))
            else:
                parts.append(IdentifierPart("glue", t.text))
        return parts

    # ------------------------------------------------------------------ IDENTIFIER (letters first)

    def _match_identifier_letters(self, i: int) -> _Match | None:
        if not self._is_letter(i) or self._is_digit(i - 1):
            return None
        letters = self.tokens[i].text
        # letters glued to digits: RTX3080, B2B, A4, MP3
        if self._is_digit(i + 1):
            return self._identifier_run(i)
        # LETTERS-digits: COVID-19, F-16, UTF-8 (the letter block must contain an upper-case letter)
        if self._is_punct(i + 1, "-") and self._is_digit(i + 2) and _has_upper(letters):
            end = i + 3
            if self._is_letter(end):
                return None
            if self._is_punct(end) and self.tokens[end].text in (".", ",", self.decimal_sep) and self._is_digit(end + 1):
                return None
            parts = [IdentifierPart("letters", letters), IdentifierPart("glue", "-"), IdentifierPart("digits", self.tokens[i + 2].text)]
            while self._is_punct(end, "-") and self._is_letter(end + 1):
                parts.append(IdentifierPart("glue", "-"))
                parts.append(IdentifierPart("letters", self.tokens[end + 1].text))
                end += 2
            if not self._is_boundary(end):
                return None
            return _Match(end, Identifier(tuple(parts)))
        # ALLCAPS block + space + plain digits (data flag)
        if self.allcaps_space_glue and letters.isupper() and self._is_space(i + 1) and self._is_digit(i + 2):
            if letters in self.identifier_stoplist or _fold(letters) in self.digits_triggers or _fold(letters) in self.tel_triggers:
                return None
            if letters in self.currency_surfaces or letters in self.units or letters in self.scales:
                return None
            d = i + 2
            end = d + 1
            if not self._is_boundary(end):
                return None
            nxt = self._tok(end)
            if nxt is not None and nxt.kind == PUNCT and nxt.text not in PROSODIC_PUNCT and nxt.text != NBSP:
                return None
            if nxt is not None and nxt.kind == PUNCT and nxt.text in (self.decimal_sep, ":", ".", "/") and self._is_digit(end + 1):
                return None
            if nxt is not None and nxt.kind == PUNCT and nxt.text in self.group_seps and self._is_digit(end + 1):
                return None
            parts = (IdentifierPart("letters", letters), IdentifierPart("glue", " "), IdentifierPart("digits", self.tokens[d].text))
            return _Match(end, Identifier(parts))
        return None

    def _identifier_run(self, i: int) -> _Match | None:
        parts: list[IdentifierPart] = []
        k = i
        n = len(self.tokens)
        while k < n:
            t = self.tokens[k]
            if t.kind == LETTER:
                parts.append(IdentifierPart("letters", t.text))
                k += 1
            elif t.kind == DIGIT:
                parts.append(IdentifierPart("digits", t.text))
                k += 1
            elif t.kind == PUNCT and t.text == "-" and self._is_letter(k + 1) and parts and parts[-1].kind != "glue":
                parts.append(IdentifierPart("glue", "-"))
                k += 1
            else:
                break
        if parts and parts[-1].kind == "glue":
            parts.pop()
            k -= 1
        # ``A1.5``-like tails are left to the number rules
        if self._is_punct(k) and self.tokens[k].text in (self.decimal_sep, ".", ":") and self._is_digit(k + 1):
            return None
        if not self._is_boundary(k):
            return None
        if not any(p.kind == "digits" for p in parts):
            return None
        return _Match(k, Identifier(tuple(parts)))

    # ------------------------------------------------------------------ SYMBOL

    def _match_symbol(self, i: int) -> _Match | None:
        t = self.tokens[i]
        if t.kind == LETTER:
            # ``x`` between digits (4x4) is an operator
            if t.text == "x" and self._is_digit(i - 1) and self._is_digit(i + 1):
                return _Match(i + 1, Symbol("x", "between_numbers"))
            return None
        if t.kind != PUNCT or t.text == NBSP:
            return None
        glyph = t.text
        if glyph in PROSODIC_PUNCT and glyph != "/":
            return self._spaced_hyphen_operator(i)
        if glyph == "#":
            if self._is_digit(i + 1):
                return _Match(i + 1, Symbol("#", "before_number"))
            return None
        if glyph == "@":
            if self._is_letter(i + 1):
                return _Match(i + 1, Symbol("@", ""))
            return None
        if glyph == "/":
            if self._is_digit(i - 1) and self._is_digit(i + 1):
                return _Match(i + 1, Symbol("/", "between_numbers"))
            return None
        if glyph == "§" and self._is_punct(i + 1, "§"):
            return _Match(i + 2, Symbol("§§", ""))
        prev = self._prev_nonspace(i)
        nxt = self._next_nonspace(i + 1)
        prev_t = self._tok(prev)
        next_t = self._tok(nxt)
        context = ""
        if glyph in ("²", "³"):
            if self._is_letter(i - 1):
                context = "after_letter"
            elif self._is_digit(i - 1):
                context = "after_number"
        elif prev_t is not None and next_t is not None and prev_t.kind == DIGIT and next_t.kind == DIGIT:
            context = "between_numbers"
        return _Match(i + 1, Symbol(glyph, context))

    def _spaced_hyphen_operator(self, i: int) -> _Match | None:
        """A spaced ``-``/en dash between numbers inside an arithmetic row (``5 - 3 = 2``)."""
        t = self.tokens[i]
        if t.text not in ("-", "–"):
            return None
        if not (self._is_space(i - 1) and self._is_space(i + 1) and self._is_digit(i + 2) and self._is_digit(i - 2)):
            return None
        if self._row_has_operator_trigger(i):
            return _Match(i + 1, Symbol("−", ""))
        return None

    def _row_has_operator_trigger(self, i: int) -> bool:
        """Walk the numeric row around token ``i`` (numbers and spaced single operators) and
        report whether it contains ``=`` or ``+``."""
        n = len(self.tokens)
        # walk right
        k = i
        while True:
            if k < n and self.tokens[k].kind == PUNCT and self.tokens[k].text in ROW_OPERATORS:
                if self.tokens[k].text in ROW_OPERATOR_TRIGGERS:
                    return True
                k += 1
                if k < n and self.tokens[k].kind == "space":
                    k += 1
                if k < n and self.tokens[k].kind == DIGIT:
                    k = self._skip_number(k)
                    if k < n and self.tokens[k].kind == "space":
                        k += 1
                    continue
            break
        # walk left
        k = i - 1
        while k >= 0:
            if self.tokens[k].kind == "space":
                k -= 1
                continue
            if self.tokens[k].kind == DIGIT:
                k -= 1
                while k >= 0 and (self.tokens[k].kind == DIGIT or (self.tokens[k].kind == PUNCT and self.tokens[k].text in (self.decimal_sep,) | self.group_seps and k >= 1 and self.tokens[k - 1].kind == DIGIT)):
                    k -= 1
                continue
            if self.tokens[k].kind == PUNCT and self.tokens[k].text in ROW_OPERATORS and k >= 1 and self.tokens[k - 1].kind == "space":
                if self.tokens[k].text in ROW_OPERATOR_TRIGGERS:
                    return True
                k -= 1
                continue
            break
        return False

    def _skip_number(self, k: int) -> int:
        parsed = self._parse_number(k)
        return parsed.end if parsed is not None else k + 1


def _fold(word: str) -> str:
    return word.casefold()


def _has_upper(text: str) -> bool:
    for ch in text:
        if ch.isupper():
            return True
    return False


__all__ = ["Span", "SpanFinder"]

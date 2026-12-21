"""Rule-based text normalization for LinnetTTS (Python reference implementation).

Pipeline: ``sanitize`` -> ``tokenize`` -> ``SpanFinder`` (+ language hooks) -> ``combine_ranges``
-> language ``Verbalizer`` -> ``assemble``. The runtime port mirrors these stages function by
function; the golden vectors in ``tests/textnorm/`` are the shared contract.

    >>> from linnet_tts_torch.textnorm import normalize
    >>> normalize("The meeting is on March 3rd at 4:30 pm.", "en")

Stdlib only; ``torch`` is never imported here.
"""

from __future__ import annotations

from dataclasses import replace

from .classes import (
    Cardinal,
    Date,
    Decimal,
    Digits,
    Electronic,
    FractionGlyph,
    Identifier,
    Measure,
    Money,
    NumberChain,
    Ordinal,
    Percent,
    Range,
    Score,
    Suffixed,
    Symbol,
    Telephone,
    Time,
    Version,
    Year,
)
from .lang import available_languages, get_language
from .lang.base import LanguageModule, SpanContext
from .ranges import combine_ranges
from .reassembly import assemble
from .sanitizer import sanitize
from .scanner import Span, SpanFinder
from .tokens import fold, is_ascii_digit, tokenize

# Bump when the output of the normalizer changes for any golden vector.
TEXTNORM_VERSION = "1"


class Normalizer:
    """Text normalizer bound to one language. Builds the language module once."""

    version = TEXTNORM_VERSION

    def __init__(self, lang: str):
        self.lang: LanguageModule = get_language(lang)
        self.code = self.lang.code
        self._finder = SpanFinder(self.lang)

    def normalize(self, text: str, *, allow_digits_passthrough: bool = False) -> str:
        """Return ``text`` with every non-standard word verbalized.

        With ``allow_digits_passthrough=False`` (default) any digit run the rules did not cover
        is read digit by digit as a last resort, so the output never contains ``0-9``.
        """
        sanitized = sanitize(text)
        if sanitized.raw_fallback:
            return text
        tokens = tokenize(sanitized.text)
        spans = self._finder.find(sanitized.text, tokens, sanitized.line_starts)
        spans = combine_ranges(tokens, spans, self.lang)
        rendered = [self.render(sp.record, sp.ctx) for sp in spans]
        out = assemble(sanitized.text, tokens, spans, rendered, self.lang, sanitized.line_starts)
        if not allow_digits_passthrough and _has_digit(out):
            out = self._read_leftover_digits(out)
        return out

    def render(self, record: object, ctx: SpanContext) -> str:
        """Dispatch one typed record to the verbalizer."""
        v = self.lang.verbalizer
        if isinstance(record, Range):
            left = self.render(record.left, ctx)
            right = self.render(record.right, replace(ctx, range_end=True))
            return v.range_join(left, right, record, ctx)
        if isinstance(record, Cardinal):
            return v.cardinal(record, ctx)
        if isinstance(record, Ordinal):
            return v.ordinal(record, ctx)
        if isinstance(record, Decimal):
            return v.decimal(record, ctx)
        if isinstance(record, Year):
            return v.year(record, ctx)
        if isinstance(record, Digits):
            return v.digits(record, ctx)
        if isinstance(record, Percent):
            return v.percent(record, ctx)
        if isinstance(record, Money):
            return v.money(record, ctx)
        if isinstance(record, Measure):
            return v.measure(record, ctx)
        if isinstance(record, Date):
            return v.date(record, ctx)
        if isinstance(record, Time):
            return v.time(record, ctx)
        if isinstance(record, Score):
            return v.score(record, ctx)
        if isinstance(record, Telephone):
            return v.telephone(record, ctx)
        if isinstance(record, Version):
            return v.version(record, ctx)
        if isinstance(record, Identifier):
            return v.identifier(record, ctx)
        if isinstance(record, Suffixed):
            return v.with_suffix(record, ctx)
        if isinstance(record, FractionGlyph):
            return v.fraction_glyph(record, ctx)
        if isinstance(record, Symbol):
            return v.symbol(record, ctx)
        if isinstance(record, Electronic):
            return v.electronic(record, ctx)
        if isinstance(record, NumberChain):
            return v.number_chain(record, ctx)
        raise TypeError(f"no verbalizer dispatch for {type(record).__name__}")

    def _read_leftover_digits(self, text: str) -> str:
        """Safety net for invariant 1: any digit run still present is read digit by digit."""
        out: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            if is_ascii_digit(text[i]):
                j = i
                while j < n and is_ascii_digit(text[j]):
                    j += 1
                words = self.lang.verbalizer.digits(Digits(text[i:j]), SpanContext())
                if out and out[-1] and out[-1][-1] not in " (\"":
                    out.append(" ")
                out.append(words)
                if j < n and text[j] not in " .,;:!?)":
                    out.append(" ")
                i = j
            else:
                out.append(text[i])
                i += 1
        return "".join(out)


_CACHE: dict[str, Normalizer] = {}


def normalize(text: str, lang: str, *, allow_digits_passthrough: bool = False) -> str:
    """Normalize ``text`` for language ``lang`` (``"en"``, ``"de"``; BCP-47 tags are reduced to
    their primary subtag). Raises ``ValueError`` for an unknown language."""
    key = fold(lang)
    norm = _CACHE.get(key)
    if norm is None:
        norm = Normalizer(key)
        _CACHE[key] = norm
    return norm.normalize(text, allow_digits_passthrough=allow_digits_passthrough)


def _has_digit(text: str) -> bool:
    for ch in text:
        if is_ascii_digit(ch):
            return True
    return False


__all__ = [
    "TEXTNORM_VERSION", "Normalizer", "normalize", "available_languages", "get_language",
    "LanguageModule", "SpanContext", "Span", "SpanFinder", "sanitize", "tokenize",
    "combine_ranges", "assemble",
]

"""Stage 1: sanitizer. Markup and Unicode clean-up before any token is looked at.

Everything here is language independent and table driven; the tables are plain tuples/dicts in
this module so that the runtime port can copy them verbatim. Passes, in order:

1. newline normalization (``\\r\\n``/``\\r`` -> ``\\n``), tabs -> spaces;
2. HTML tags removed (``<b>``, ``</p>``, ``<br/>``);
3. HTML entities decoded (``&amp;``, ``&#8217;``, ``&#x2019;``);
4. markdown links/images reduced to their text (``[text](url)`` -> ``text``);
5. markdown line markers removed at line starts (``# ``, ``- ``, ``* ``, ``> ``; a marker alone
   on its line too, and a Unicode hyphen of the character map counts as ``-``);
6. emphasis markers and back-ticks removed (``**``, ``__``, word-boundary ``*``/``_``);
7. character map: composition of combining sequences (explicit table, no NFC), digits of other
   scripts -> ASCII, typographic apostrophes -> ``'``, ellipsis -> ``...``, Unicode hyphens ->
   ``-``, NBSP/NNBSP/thin space -> U+00A0 between digits else space, zero-width characters and
   soft hyphens removed, emoji and non-Latin letters removed together with one adjacent space;
8. raw fallback: if no Latin letter, ASCII digit or fraction glyph survived, the original input
   is returned unchanged (``sanitized.raw_fallback = True``);
9. whitespace collapse: each newline and each run of spaces becomes one space, the ends are
   trimmed, and the offsets at which input lines started are recorded (``line_starts``).

Glyphs such as the vulgar fractions, superscripts, multiplication/minus signs, arrows, section
and degree signs are deliberately left untouched: the scanner classifies them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .classes import FRACTION_GLYPHS
from .tokens import fold, is_alnum, is_ascii_digit, is_latin_letter

# ---------------------------------------------------------------- tables

# Combining mark + base letter -> precomposed letter. Covers Latin-1, the German umlauts and the
# common accents of Western/Central European languages.
_COMPOSE: dict[tuple[str, str], str] = {}


def _add_compose(mark: str, pairs: str) -> None:
    items = pairs.split()
    for item in items:
        base, composed = item[0], item[1]
        _COMPOSE[(base, mark)] = composed


_add_compose("̀", "AÀ EÈ IÌ OÒ UÙ aà eè iì oò uù")
_add_compose("́", "AÁ EÉ IÍ OÓ UÚ YÝ aá eé ií oó uú yý "
                       "CĆ cć NŃ nń SŚ sś ZŹ zź LĹ lĺ RŔ rŕ")
_add_compose("̂", "AÂ EÊ IÎ OÔ UÛ aâ eê iî oô uû")
_add_compose("̃", "AÃ NÑ OÕ aã nñ oõ")
_add_compose("̈", "AÄ EË IÏ OÖ UÜ YŸ aä eë iï oö uü yÿ")
_add_compose("̊", "AÅ aå")
_add_compose("̧", "CÇ cç SŞ sş")
_add_compose("̌", "CČ cč SŠ sš ZŽ zž EĚ eě RŘ rř")

# First code point of each block of ten decimal digits (Unicode category Nd) outside ASCII.
_ND_BLOCK_STARTS = (
    0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6,
    0x0D66, 0x0DE6, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0,
    0x1A80, 0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0,
    0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x11066, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6,
    0x1E950, 0x1FBF0,
)

# Single-character replacements applied everywhere.
_CHAR_MAP = {
    "’": "'",   # right single quotation mark
    "ʼ": "'",   # modifier letter apostrophe
    "…": "...",  # horizontal ellipsis
    "‐": "-",   # hyphen
    "‑": "-",   # non-breaking hyphen
    "⁃": "-",   # hyphen bullet
    "´": "'",   # acute accent used as apostrophe
    "′": "'",   # prime
}

# Group-separator spaces: kept as U+00A0 between two digits, a plain space elsewhere.
_GROUP_SPACES = frozenset((" ", " ", " ", " ", " "))

# Removed without touching neighbouring spaces.
_ZERO_WIDTH = frozenset(("­", "​", "‌", "‍", "⁠", "﻿", "᠎"))

# Named HTML entities the sanitizer understands.
_ENTITIES = {
    "amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'", "nbsp": " ", "hellip": "…",
    "mdash": "—", "ndash": "–", "rsquo": "’", "lsquo": "‘", "rdquo": "”",
    "ldquo": "“", "bdquo": "„", "laquo": "«", "raquo": "»", "euro": "€",
    "pound": "£", "yen": "¥", "cent": "¢", "deg": "°", "copy": "©",
    "reg": "®", "trade": "™", "times": "×", "minus": "−", "plusmn": "±",
    "frac12": "½", "frac14": "¼", "frac34": "¾", "sup2": "²", "sup3": "³",
    "middot": "·", "bull": "•", "sect": "§", "para": "¶", "permil": "‰",
    "rarr": "→", "larr": "←", "le": "≤", "ge": "≥", "ne": "≠",
    "auml": "ä", "ouml": "ö", "uuml": "ü", "Auml": "Ä", "Ouml": "Ö",
    "Uuml": "Ü", "szlig": "ß", "eacute": "é", "egrave": "è", "agrave": "à",
    "ccedil": "ç", "ntilde": "ñ",
}

_LINE_MARKERS = frozenset("-*+>")

# Inclusive code point ranges of letters of other scripts (removed as "silent" together with one
# adjacent space). Explicit, like the Latin table in ``tokens.py``; decimal digits inside these
# blocks are mapped to ASCII first and never reach this table.
_OTHER_SCRIPT_RANGES = (
    (0x0370, 0x03FF),   # Greek and Coptic
    (0x0400, 0x052F),   # Cyrillic, Cyrillic Supplement
    (0x0530, 0x058F),   # Armenian
    (0x0590, 0x05FF),   # Hebrew
    (0x0600, 0x08FF),   # Arabic, Syriac, Thaana, NKo, Samaritan, Mandaic, Arabic Extended
    (0x0900, 0x0DFF),   # Indic scripts
    (0x0E00, 0x0FFF),   # Thai, Lao, Tibetan
    (0x1000, 0x139F),   # Myanmar, Georgian, Hangul Jamo, Ethiopic
    (0x13A0, 0x1DBF),   # Cherokee, Canadian syllabics, Ogham, Runic, Khmer, Mongolian, ...
    (0x1F00, 0x1FFF),   # Greek Extended
    (0x2C00, 0x2C5F),   # Glagolitic
    (0x2C80, 0x2DFF),   # Coptic, Georgian Supplement, Tifinagh, Ethiopic Extended, Cyrillic Extended-A
    (0x2E80, 0x2FDF),   # CJK radicals
    (0x3040, 0x31FF),   # Hiragana, Katakana, Bopomofo, Hangul compatibility Jamo
    (0x3400, 0x4DBF),   # CJK Extension A
    (0x4E00, 0x9FFF),   # CJK unified ideographs
    (0xA000, 0xA6FF),   # Yi, Lisu, Vai, Cyrillic Extended-B, Bamum
    (0xA800, 0xA82F),   # Syloti Nagri
    (0xA840, 0xABFF),   # Phags-pa, Saurashtra, Kayah Li, Rejang, Javanese, Cham, Tai Viet, Meetei Mayek
    (0xAC00, 0xD7AF),   # Hangul syllables
    (0xF900, 0xFAFF),   # CJK compatibility ideographs
    (0xFB1D, 0xFDFF),   # Hebrew and Arabic presentation forms A
    (0xFE70, 0xFEFC),   # Arabic presentation forms B
    (0xFF21, 0xFFDC),   # full-width Latin letters, half-width Katakana and Hangul
    (0x10000, 0x1EFFF),  # supplementary scripts and mathematical alphanumerics (emoji excluded above)
    (0x20000, 0x3FFFF),  # CJK Extensions B and later
)


# ---------------------------------------------------------------- character classes


def _is_emoji_like(o: int) -> bool:
    """Emoji, pictographs, dingbats, variation selectors and emoji modifiers."""
    return (
        0x1F000 <= o <= 0x1FAFF
        or 0x2600 <= o <= 0x26FF
        or 0x2700 <= o <= 0x27BF
        or 0x2B00 <= o <= 0x2BFF
        or 0xFE00 <= o <= 0xFE0F
        or 0xE0000 <= o <= 0xE007F
        or o == 0x20E3
    )


def _is_combining(o: int) -> bool:
    return 0x0300 <= o <= 0x036F


def _other_script_digit(ch: str) -> str | None:
    o = ord(ch)
    if o < _ND_BLOCK_STARTS[0]:
        return None
    for start in _ND_BLOCK_STARTS:
        if start <= o < start + 10:
            return chr(ord("0") + (o - start))
    return None


def _is_silent(ch: str) -> bool:
    """A character removed together with one adjacent space: emoji or a letter of another
    script (a code point of ``_OTHER_SCRIPT_RANGES`` that is not a decimal digit)."""
    o = ord(ch)
    if _is_emoji_like(o):
        return True
    if o < 0x370 or is_latin_letter(ch):
        return False
    if _other_script_digit(ch) is not None:
        return False
    for lo, hi in _OTHER_SCRIPT_RANGES:
        if lo <= o <= hi:
            return True
    return False


# ---------------------------------------------------------------- passes


def _normalize_newlines(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\r":
            out.append("\n")
            if i + 1 < n and text[i + 1] == "\n":
                i += 1
        elif ch == "\t" or ch == "\x0b" or ch == "\x0c":
            out.append(" ")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _strip_tags(text: str) -> str:
    """Remove ``<tag ...>`` and ``</tag>``; ``<br>`` and block closers become a newline."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "<" and i + 1 < n and (text[i + 1] == "/" or is_latin_letter(text[i + 1])):
            j = i + 1
            while j < n and text[j] != ">" and text[j] != "\n" and j - i < 200:
                j += 1
            if j < n and text[j] == ">":
                name_start = i + 1
                if text[name_start] == "/":
                    name_start += 1
                k = name_start
                while k < j and is_latin_letter(text[k]):
                    k += 1
                name = fold(text[name_start:k])
                if name in ("br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
                    out.append("\n")
                i = j + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _decode_entities(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "&":
            j = i + 1
            while j < n and j - i <= 10 and (is_alnum(text[j]) or text[j] == "#"):
                j += 1
            if j < n and text[j] == ";" and j > i + 1:
                body = text[i + 1:j]
                decoded: str | None = None
                if body.startswith("#x") or body.startswith("#X"):
                    hex_digits = body[2:]
                    if hex_digits and all(c in "0123456789abcdefABCDEF" for c in hex_digits):
                        decoded = _codepoint(int(hex_digits, 16))
                elif body.startswith("#"):
                    dec_digits = body[1:]
                    if dec_digits and all(is_ascii_digit(c) for c in dec_digits):
                        decoded = _codepoint(int(dec_digits))
                else:
                    decoded = _ENTITIES.get(body)
                if decoded is not None:
                    out.append(decoded)
                    i = j + 1
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def _codepoint(value: int) -> str | None:
    if 0 < value <= 0x10FFFF and not (0xD800 <= value <= 0xDFFF):
        return chr(value)
    return None


def _next_positions(text: str, stop: str) -> list[int]:
    """``nxt[i]`` = smallest ``j >= i`` with ``text[j]`` equal to ``stop`` or a newline, else
    ``len(text)``. One backward pass; keeps the link reduction linear."""
    n = len(text)
    nxt = [n] * (n + 1)
    for i in range(n - 1, -1, -1):
        nxt[i] = i if (text[i] == stop or text[i] == "\n") else nxt[i + 1]
    return nxt


def _reduce_links(text: str) -> str:
    """``[text](url)`` -> ``text``; ``![alt](url)`` -> ``alt``."""
    out: list[str] = []
    i = 0
    n = len(text)
    next_close = _next_positions(text, "]")
    next_paren = _next_positions(text, ")")
    while i < n:
        ch = text[i]
        if ch == "[" or (ch == "!" and i + 1 < n and text[i + 1] == "["):
            open_at = i if ch == "[" else i + 1
            j = next_close[open_at + 1]
            if j < n and text[j] == "]" and j + 1 < n and text[j + 1] == "(":
                k = next_paren[j + 2]
                if k < n and text[k] == ")":
                    out.append(text[open_at + 1:j])
                    i = k + 1
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_line_markers(text: str) -> str:
    """Remove list/heading/quote markers at the start of every line. A run of markers goes in
    one forward scan (``- - 4`` -> ``4``), so the result is a fixed point of this function and
    the time is linear in the line length."""
    out: list[str] = []
    for line_no, line in enumerate(text.split("\n")):
        if line_no:
            out.append("\n")
        # leading spaces stay; each marker found after them is skipped and the scan goes on
        # behind it, where further spaces and markers may follow
        n = len(line)
        i = 0
        while True:
            start = i
            while i < n and line[i] == " ":
                i += 1
            out.append(line[start:i])
            skip = _line_marker_len(line, i)
            if skip == 0:
                break
            i = min(i + skip, n)
        out.append(line[i:])
    return "".join(out)


def _line_marker_len(line: str, i: int) -> int:
    """Length of the marker at ``line[i:]`` (the marker and the space after it), ``0`` when
    there is none."""
    n = len(line)
    if i >= n:
        return 0
    if line[i] == "#":
        j = i
        while j < n and line[j] == "#" and j - i < 6:
            j += 1
        # ``# text`` or a heading marker alone on its line (``#`` followed by a line break)
        return j - i + 1 if j == n or line[j] == " " else 0
    # a Unicode hyphen of the character map counts as ``-``
    marker = _CHAR_MAP.get(line[i], line[i])
    if marker in _LINE_MARKERS and (i + 1 == n or line[i + 1] == " "):
        return 2
    return 0


def _strip_emphasis(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "`":
            i += 1
            continue
        if ch in "*_":
            if i + 1 < n and text[i + 1] == ch:
                i += 2
                continue
            prev_alnum = i > 0 and _is_word_char(text[i - 1])
            next_alnum = i + 1 < n and _is_word_char(text[i + 1])
            if prev_alnum != next_alnum:
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_word_char(ch: str) -> bool:
    return is_ascii_digit(ch) or is_latin_letter(ch)


def _map_characters(text: str) -> str:
    """Pass 7: the character map (see the module docstring)."""
    chars = list(text)
    n = len(chars)
    out: list[str] = []
    i = 0
    while i < n:
        ch = chars[i]
        o = ord(ch)
        if _is_combining(o):
            if out:
                composed = _COMPOSE.get((out[-1], ch))
                if composed is not None:
                    out[-1] = composed
            i += 1
            continue
        if ch in _ZERO_WIDTH:
            i += 1
            continue
        if _is_silent(ch):
            # Remove the whole silent run together with one adjacent space (the previous one
            # when present, otherwise the following one).
            j = i + 1
            while j < n and (_is_silent(chars[j]) or _is_combining(ord(chars[j])) or chars[j] in _ZERO_WIDTH):
                j += 1
            if out and out[-1] == " ":
                out.pop()
            elif j < n and chars[j] == " ":
                j += 1
            i = j
            continue
        digit = _other_script_digit(ch)
        if digit is not None:
            out.append(digit)
            i += 1
            continue
        mapped = _CHAR_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
            i += 1
            continue
        if ch in _GROUP_SPACES:
            prev_digit = bool(out) and is_ascii_digit(out[-1])
            next_digit = i + 1 < n and is_ascii_digit(chars[i + 1])
            out.append(" " if prev_digit and next_digit else " ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_speakable(text: str) -> bool:
    """Something the scanner can turn into words survived: a Latin letter, an ASCII digit or a
    fraction glyph (``½`` alone is read as a fraction)."""
    for ch in text:
        if is_ascii_digit(ch) or is_latin_letter(ch) or ch in FRACTION_GLYPHS:
            return True
    return False


# ---------------------------------------------------------------- result


@dataclass(frozen=True)
class Sanitized:
    """``text`` is single-line with single spaces and trimmed ends. ``line_starts`` holds the
    offsets in ``text`` at which an input line began (always includes 0 when text is non-empty).
    ``raw_fallback`` is True when nothing speakable survived and ``text`` is the untouched input."""

    text: str
    line_starts: tuple[int, ...]
    raw_fallback: bool = False


def sanitize(text: str) -> Sanitized:
    work = _normalize_newlines(text)
    work = _strip_tags(work)
    work = _decode_entities(work)
    work = _reduce_links(work)
    work = _strip_line_markers(work)
    work = _strip_emphasis(work)
    work = _map_characters(work)
    if not _is_speakable(work):
        return Sanitized(text=text, line_starts=(0,), raw_fallback=True)
    return _collapse_whitespace(work)


def _collapse_whitespace(text: str) -> Sanitized:
    out: list[str] = []
    line_starts: list[int] = []
    pending_space = False
    at_line_start = True
    for ch in text:
        if ch == "\n":
            pending_space = True
            at_line_start = True
            continue
        if ch == " ":
            pending_space = True
            continue
        if pending_space and out:
            out.append(" ")
        pending_space = False
        if at_line_start:
            line_starts.append(len(out))
            at_line_start = False
        out.append(ch)
    return Sanitized(text="".join(out), line_starts=tuple(line_starts), raw_fallback=False)


__all__ = ["Sanitized", "sanitize"]

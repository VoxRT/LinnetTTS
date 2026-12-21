"""Hand-written tokenizer and character helpers for the text normalizer.

The sanitized text is split into four kinds of tokens, each carrying its offsets into the
sanitized string:

* ``digit``  - a maximal run of ASCII digits ``0-9`` (other scripts were mapped by the sanitizer);
* ``letter`` - a maximal run of Latin letters (ASCII, Latin-1, Latin Extended; see
  :func:`is_latin_letter`);
* ``space``  - one ASCII space (the sanitizer collapses whitespace, so runs are length 1);
* ``punct``  - any other single character (punctuation, symbols, U+00A0 group separators, ...).

No regular expressions and no Unicode database are used anywhere in the normalizer: the
character classes and the case tables below are explicit, so that the runtime port can copy
them verbatim. Case handling is the *simple* one-to-one mapping of the Latin ranges (no
``U+00DF`` -> ``ss`` expansion); :func:`fold` is the one lower-casing function used by the core
and by every language module.
"""

from __future__ import annotations

from dataclasses import dataclass

DIGIT = "digit"
LETTER = "letter"
SPACE = "space"
PUNCT = "punct"

# Inclusive code point ranges that count as Latin letters. Kept explicit (no Unicode database)
# so that the runtime port can use the very same table.
_LATIN_LETTER_RANGES = (
    (0x41, 0x5A),      # A-Z
    (0x61, 0x7A),      # a-z
    (0xAA, 0xAA),      # feminine ordinal indicator
    (0xB5, 0xB5),      # micro sign
    (0xBA, 0xBA),      # masculine ordinal indicator
    (0xC0, 0xD6),      # Latin-1 letters (without the multiplication sign)
    (0xD8, 0xF6),      # Latin-1 letters (without the division sign)
    (0xF8, 0x2AF),     # Latin-1 tail, Latin Extended-A/B, IPA extensions
    (0x1E00, 0x1EFF),  # Latin Extended Additional
    (0x2C60, 0x2C7F),  # Latin Extended-C
    (0xA720, 0xA7FF),  # Latin Extended-D
)

# Simple case pairs of the Latin script, as (first_upper, last_upper, parity, delta) rules:
# every code point ``u`` in ``first..last`` with ``u % 2 == parity`` (``parity = -1``: every
# code point) is an upper-case letter whose lower-case form is ``u + delta``.
_CASE_PAIR_RULES = (
    (0x41, 0x5A, -1, 0x20),       # A-Z -> a-z
    (0xC0, 0xD6, -1, 0x20),       # Latin-1 A grave .. O diaeresis
    (0xD8, 0xDE, -1, 0x20),       # Latin-1 O stroke .. Thorn
    (0x100, 0x12F, 0, 1),         # Latin Extended-A, even = upper (A macron .. I ogonek)
    (0x132, 0x137, 0, 1),         # IJ .. K cedilla (the dotted/dotless I pair is skipped)
    (0x139, 0x148, 1, 1),         # L acute .. N caron, odd = upper
    (0x14A, 0x177, 0, 1),         # Eng .. Y circumflex, even = upper
    (0x179, 0x17E, 1, 1),         # Z acute .. Z caron, odd = upper
    (0x1CD, 0x1DC, 1, 1),         # Latin Extended-B carons, odd = upper
    (0x1DE, 0x1EF, 0, 1),         # A diaeresis macron .. Ezh caron, even = upper
    (0x1F8, 0x21F, 0, 1),         # N grave .. H caron, even = upper
    (0x222, 0x233, 0, 1),         # Ou .. Y macron, even = upper
    (0x1E00, 0x1E95, 0, 1),       # Latin Extended Additional, even = upper
    (0x1EA0, 0x1EFF, 0, 1),       # Vietnamese letters, even = upper
)

_TO_LOWER: dict[str, str] = {}
_TO_UPPER: dict[str, str] = {}
for _lo, _hi, _parity, _delta in _CASE_PAIR_RULES:
    for _u in range(_lo, _hi + 1):
        if _parity < 0 or _u % 2 == _parity:
            _TO_LOWER[chr(_u)] = chr(_u + _delta)
            _TO_UPPER[chr(_u + _delta)] = chr(_u)
_TO_LOWER["\u0178"] = "\u00ff"   # Y diaeresis
_TO_UPPER["\u00ff"] = "\u0178"


def is_latin_letter(ch: str) -> bool:
    """True for a character the normalizer treats as a letter of the Latin script."""
    o = ord(ch)
    for lo, hi in _LATIN_LETTER_RANGES:
        if lo <= o <= hi:
            return True
    return False


def is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def is_alnum(ch: str) -> bool:
    return is_ascii_digit(ch) or is_latin_letter(ch)


def is_upper_letter(ch: str) -> bool:
    """A Latin letter that has a distinct lower-case form (``A``, ``Ä``, ``Š``)."""
    return ch in _TO_LOWER


def is_lower_letter(ch: str) -> bool:
    """A Latin letter that has a distinct upper-case form (``a``, ``ä``, ``š``; not ``ß``)."""
    return ch in _TO_UPPER


def to_lower(ch: str) -> str:
    return _TO_LOWER.get(ch, ch)


def to_upper(ch: str) -> str:
    return _TO_UPPER.get(ch, ch)


def fold(text: str) -> str:
    """Lower-case ``text`` character by character with the simple Latin case table. This is
    the only case folding the normalizer uses (both for input words and for lexicon lists)."""
    return "".join(_TO_LOWER.get(ch, ch) for ch in text)


def is_upper(text: str) -> bool:
    """Mirror of ``str.isupper`` over the Latin case table: at least one cased letter and no
    lower-case letter."""
    cased = False
    for ch in text:
        if ch in _TO_UPPER:
            return False
        if ch in _TO_LOWER:
            cased = True
    return cased


def is_lower(text: str) -> bool:
    """Mirror of ``str.islower``: at least one cased letter and no upper-case letter."""
    cased = False
    for ch in text:
        if ch in _TO_LOWER:
            return False
        if ch in _TO_UPPER:
            cased = True
    return cased


def capitalize_first(text: str) -> str:
    """Upper-case the first letter or digit of ``text`` when it is a lower-case Latin letter;
    anything else (a capital, a digit, a letter without a case pair) leaves ``text`` unchanged."""
    for idx, ch in enumerate(text):
        if is_alnum(ch):
            if ch in _TO_UPPER:
                return text[:idx] + _TO_UPPER[ch] + text[idx + 1:]
            return text
    return text


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    start: int  # offset of the first character in the sanitized text
    end: int    # offset one past the last character

    def is_digit(self) -> bool:
        return self.kind == DIGIT

    def is_letter(self) -> bool:
        return self.kind == LETTER

    def is_space(self) -> bool:
        return self.kind == SPACE

    def is_punct(self, text: str | None = None) -> bool:
        if self.kind != PUNCT:
            return False
        return text is None or self.text == text


def tokenize(text: str) -> list[Token]:
    """Split sanitized text into tokens. Linear in the length of the text."""
    tokens: list[Token] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if is_ascii_digit(ch):
            j = i + 1
            while j < n and is_ascii_digit(text[j]):
                j += 1
            tokens.append(Token(DIGIT, text[i:j], i, j))
        elif is_latin_letter(ch):
            j = i + 1
            while j < n and is_latin_letter(text[j]):
                j += 1
            tokens.append(Token(LETTER, text[i:j], i, j))
        elif ch == " ":
            j = i + 1
            while j < n and text[j] == " ":
                j += 1
            tokens.append(Token(SPACE, text[i:j], i, j))
        else:
            j = i + 1
            tokens.append(Token(PUNCT, ch, i, j))
        i = j
    return tokens

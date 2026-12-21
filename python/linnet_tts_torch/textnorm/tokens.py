"""Hand-written tokenizer for the text normalizer.

The sanitized text is split into four kinds of tokens, each carrying its offsets into the
sanitized string:

* ``digit``  - a maximal run of ASCII digits ``0-9`` (other scripts were mapped by the sanitizer);
* ``letter`` - a maximal run of Latin letters (ASCII, Latin-1, Latin Extended; see
  :func:`is_latin_letter`);
* ``space``  - one ASCII space (the sanitizer collapses whitespace, so runs are length 1);
* ``punct``  - any other single character (punctuation, symbols, U+00A0 group separators, ...).

No regular expressions are used; the loop is linear and mirrors one-to-one into other languages.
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

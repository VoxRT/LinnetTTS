"""Stage 4: reassembly. Splices the verbalized spans back into the sanitized text.

Core rules (identical for every language):

* text outside spans is copied as written (punctuation and case preserved);
* **sentence-start capitalization**: the first letter of a span is upper-cased when the span
  starts the input or follows ``.``, ``!`` or ``?`` (closing/opening quotes and brackets are
  transparent). A ``...`` is not a sentence end, nor are ``:`` and ``;``, nor a dot inside another
  span (``3.14``), nor an abbreviation dot (``LangHooks.abbrev_guard`` says ``keep_dot``);
* **consumed-dot restoration**: a span that swallowed a dot (``a.m.``, ``15.12.``, ``5 Std.``)
  gets its dot back iff it ends the input or ``LangHooks.sentence_start(right)`` is True;
* a space is inserted where a span and a neighbouring letter/digit would otherwise touch
  (``#5`` -> ``number five``, ``x`` + squared);
* remaining U+00A0 group separators become spaces, runs of spaces collapse to one, the ends are
  trimmed.
"""

from __future__ import annotations

from .classes import (
    CLOSING_PUNCT,
    GUARD_KEEP_DOT,
    OPENING_PUNCT,
    SENTENCE_FINAL,
)
from .lang.base import LanguageModule
from .scanner import Span, right_text
from .tokens import LETTER, PUNCT, Token, is_alnum


def assemble(text: str, tokens: list[Token], spans: list[Span], rendered: list[str], lang: LanguageModule,
             line_starts: tuple[int, ...] = (0,)) -> str:
    in_span = [False] * len(tokens)
    for sp in spans:
        for k in range(sp.start, sp.end):
            in_span[k] = True

    pieces: list[str] = []
    trailing_alnum = False  # the last emitted span text ended with a letter/digit
    i = 0
    s = 0
    while i < len(tokens):
        if s < len(spans) and spans[s].start == i:
            sp = spans[s]
            out = rendered[s]
            if out:
                if _at_sentence_start(text, tokens, line_starts, in_span, sp, lang):
                    out = _capitalize(out)
                if sp.consumed_dot and _restore_dot(text, tokens, line_starts, sp, lang):
                    out += "."
                if pieces and is_alnum(pieces[-1][-1]) and is_alnum(out[0]):
                    pieces.append(" ")
                pieces.append(out)
                trailing_alnum = is_alnum(out[-1])
            i = sp.end
            s += 1
            continue
        tok = tokens[i]
        if tok.kind == "space":
            pieces.append(" ")
            trailing_alnum = False
        else:
            txt = " " if tok.text == " " else tok.text
            if trailing_alnum and is_alnum(txt[0]):
                pieces.append(" ")
            pieces.append(txt)
            trailing_alnum = False
        i += 1
    return _collapse("".join(pieces))


def _collapse(text: str) -> str:
    out: list[str] = []
    pending = False
    for ch in text:
        if ch == " ":
            pending = True
            continue
        if pending and out:
            out.append(" ")
        pending = False
        out.append(ch)
    return "".join(out)


def _capitalize(text: str) -> str:
    for idx, ch in enumerate(text):
        if is_alnum(ch):
            if ch.islower():
                up = ch.upper()
                if len(up) == 1:
                    return text[:idx] + up + text[idx + 1:]
            return text
    return text


def _restore_dot(text: str, tokens: list[Token], line_starts: tuple[int, ...], sp: Span, lang: LanguageModule) -> bool:
    right = right_text(text, tokens, line_starts, sp.end)
    if right == "":
        return True
    return lang.hooks.sentence_start(right)


def _at_sentence_start(text: str, tokens: list[Token], line_starts: tuple[int, ...], in_span: list[bool], sp: Span, lang: LanguageModule) -> bool:
    k = sp.start - 1
    # opening quotes/brackets and spaces directly before the span are transparent
    while k >= 0 and (tokens[k].kind == "space" or (tokens[k].kind == PUNCT and tokens[k].text in OPENING_PUNCT)):
        k -= 1
    if k < 0:
        return True
    # closing quotes/brackets after the sentence-final mark are transparent too
    while k >= 0 and tokens[k].kind == PUNCT and tokens[k].text in CLOSING_PUNCT and not in_span[k]:
        k -= 1
    if k < 0:
        return True
    t = tokens[k]
    if t.kind != PUNCT or t.text not in SENTENCE_FINAL:
        return False
    if in_span[k]:
        return False
    if t.text != ".":
        return True
    # ``...`` is a pause, not a sentence end
    if k >= 1 and tokens[k - 1].kind == PUNCT and tokens[k - 1].text == ".":
        return False
    # abbreviation dot: ``Dr.``, ``No.``, ``z. B.``
    if k >= 1 and tokens[k - 1].kind == LETTER and not in_span[k - 1]:
        word = tokens[k - 1].text + "."
        left = _left_words_before(tokens, k - 1)
        right = right_text(text, tokens, line_starts, k + 1)
        if lang.hooks.abbrev_guard(word, left, right) == GUARD_KEEP_DOT:
            return False
    return True


def _left_words_before(tokens: list[Token], idx: int) -> tuple[str, ...]:
    words: list[str] = []
    k = idx - 1
    while k >= 0 and len(words) < 2:
        t = tokens[k]
        if t.kind == LETTER:
            words.append(t.text)
        elif t.kind == PUNCT and t.text == "." and k >= 1 and tokens[k - 1].kind == LETTER:
            words.append(tokens[k - 1].text + ".")
            k -= 1
        k -= 1
    return tuple(words)


__all__ = ["assemble"]

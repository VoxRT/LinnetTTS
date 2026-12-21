"""Language module 'en': tables in data/en, ``EnglishVerbalizer`` and ``EnglishHooks``.

Reading conventions (language specification, part C): US-style cardinals without ``and``
(``one hundred twenty three``), years in pairs (``nineteen ninety nine``, ``two thousand
five``), ``and`` between dollars and cents, 12-hour times with ``A M`` / ``P M``, 24-hour times
with ``hundred``, telephone numbers digit by digit with a comma between groups, letter blocks
passed through as written.
"""

from __future__ import annotations

from ..base import LanguageModule, load_tables
from .hooks import EnglishHooks
from .verbalizer import EnglishVerbalizer


def build() -> LanguageModule:
    patterns, lexicon = load_tables("en")
    return LanguageModule(
        code="en",
        patterns=patterns,
        lexicon=lexicon,
        hooks=EnglishHooks(patterns, lexicon),
        verbalizer=EnglishVerbalizer(patterns, lexicon),
    )


__all__ = ["EnglishHooks", "EnglishVerbalizer", "build"]

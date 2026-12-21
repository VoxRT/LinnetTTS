"""Language module 'de': tables in data/de, German Verbalizer and LangHooks.

* :mod:`.numbers` - cardinal / ordinal-stem / year spelling from the lexicon tables;
* :mod:`.hooks` - ``DeHooks`` (dot after a number, sentence starts, year context, attached
  suffixes, grammatical case, the form of 1, abbreviation dots);
* :mod:`.verbalizer` - ``DeVerbalizer`` (one method per record class).
"""

from __future__ import annotations

from ..base import LanguageModule, load_tables
from .hooks import DeHooks
from .verbalizer import DeVerbalizer


def build() -> LanguageModule:
    patterns, lexicon = load_tables("de")
    hooks = DeHooks(patterns, lexicon)
    verbalizer = DeVerbalizer(patterns, lexicon, hooks)
    return LanguageModule("de", patterns, lexicon, hooks, verbalizer)


__all__ = ["build"]

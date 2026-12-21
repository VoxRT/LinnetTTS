"""Language module 'de': tables in data/de, ``GermanVerbalizer`` and ``GermanHooks``.

* :mod:`.numbers` - cardinal / ordinal-stem / year spelling from the lexicon tables;
* :mod:`.hooks` - ``GermanHooks`` (dot after a number, sentence starts, year context, attached
  suffixes, grammatical case, the form of 1, abbreviation dots);
* :mod:`.verbalizer` - ``GermanVerbalizer`` (one method per record class).
"""

from __future__ import annotations

from ..base import LanguageModule, load_tables
from .hooks import GermanHooks
from .verbalizer import GermanVerbalizer


def build() -> LanguageModule:
    patterns, lexicon = load_tables("de")
    return LanguageModule(
        code="de",
        patterns=patterns,
        lexicon=lexicon,
        hooks=GermanHooks(patterns, lexicon),
        verbalizer=GermanVerbalizer(patterns, lexicon),
    )


__all__ = ["GermanHooks", "GermanVerbalizer", "build"]

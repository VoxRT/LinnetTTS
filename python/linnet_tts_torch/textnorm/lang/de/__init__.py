"""Language module 'de': tables in data/de, Verbalizer and LangHooks to be implemented here.

``build()`` must return a ``LanguageModule`` built from ``load_tables("de")``, a Verbalizer
subclass and a LangHooks subclass (see lang/base.py and data/schema.md).
"""

from __future__ import annotations

from ..base import LanguageModule


def build() -> LanguageModule:
    raise NotImplementedError("text normalizer language 'de' is not implemented yet")

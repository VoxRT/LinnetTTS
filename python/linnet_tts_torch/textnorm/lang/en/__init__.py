"""Language module 'en': tables in data/en, Verbalizer and LangHooks to be implemented here.

``build()`` must return a ``LanguageModule`` built from ``load_tables("en")``, a Verbalizer
subclass and a LangHooks subclass (see lang/base.py and data/schema.md).
"""

from __future__ import annotations

from ..base import LanguageModule


def build() -> LanguageModule:
    raise NotImplementedError("text normalizer language 'en' is not implemented yet")

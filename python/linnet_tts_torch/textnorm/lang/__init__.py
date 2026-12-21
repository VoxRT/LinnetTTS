"""Language registry. Each entry names a module exposing ``build() -> LanguageModule``."""

from __future__ import annotations

import importlib

from .base import LanguageModule

# language code -> sub-module of this package exposing ``build()``
_REGISTRY: dict[str, str] = {
    "en": ".en",
    "de": ".de",
}


def available_languages() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def get_language(code: str) -> LanguageModule:
    """Build the language module for ``code`` (BCP-47 primary subtag, lower case).

    Raises ``ValueError`` for an unknown code and ``NotImplementedError`` while a registered
    language has no implementation yet.
    """
    key = code.lower().split("-")[0].split("_")[0]
    if key not in _REGISTRY:
        raise ValueError(f"unknown text normalizer language {code!r}; available: {', '.join(available_languages())}")
    module = importlib.import_module(_REGISTRY[key], __package__)
    return module.build()


__all__ = ["LanguageModule", "available_languages", "get_language"]

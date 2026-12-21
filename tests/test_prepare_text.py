"""Text normalization in the PyTorch package's synthesis path, without weights.

`prepare_text` is the funnel `Linnet.generate` / `Linnet.stream` / `Linnet.normalize_text` share;
`Linnet` picks the language from the weight metadata (`en` when absent) and `set_language` only
fails on unknown codes. The model here is a tiny random one; no tokenizer file is needed because
only the text side is exercised.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

from linnet_tts_torch import (  # noqa: E402
    DEFAULT_TEXT_LANGUAGE,
    DecoderConfig,
    FlowLM,
    Linnet,
    LMConfig,
    VocosDecoder,
    __textnorm_version__,
    prepare_text,
)
from linnet_tts_torch.synth import text_language_from_metadata  # noqa: E402
from linnet_tts_torch.textnorm import TEXTNORM_VERSION, Normalizer  # noqa: E402


def _has_digit(s: str) -> bool:
    return any(c.isdigit() for c in s)


@pytest.fixture(scope="module")
def tiny() -> Linnet:
    torch.manual_seed(0)
    lm = FlowLM(LMConfig(n_layers=1, head_depth=1))
    dec = VocosDecoder(DecoderConfig(n_low=1, n_high=1))
    return Linnet(lm, dec, tokenizer=None)  # type: ignore[arg-type]  # text side only


def test_version_and_default_language():
    assert __textnorm_version__ == TEXTNORM_VERSION == "1"
    assert DEFAULT_TEXT_LANGUAGE == "en"


def test_prepare_text_funnel():
    en = Normalizer("en")
    assert prepare_text("I have 2 cats.", en) == "I have two cats."
    assert prepare_text("I have 2 cats.", en, normalize=False) == "I have 2 cats."
    assert prepare_text("I have 2 cats.", None) == "I have 2 cats."  # no rules for the language: as given
    spoken = prepare_text("Call me at 5 pm", en)
    assert not _has_digit(spoken) and spoken != "Call me at 5 pm"
    # The passthrough flag only matters for digit runs no rule covered.
    assert prepare_text("Call 911 now", en, allow_digits_passthrough=True) == prepare_text("Call 911 now", en)
    assert not _has_digit(prepare_text("Call 911 now", en))
    # Already spoken-form text is left alone (the golden-vector inputs of the audio tests).
    for text in ["Hello there.", "The meeting is at nine.", "The quick brown fox jumps over the lazy dog."]:
        assert prepare_text(text, en) == text


def test_model_language_and_normalize_text(tiny: Linnet):
    assert tiny.language == "en" and tiny.normalizer is not None
    assert tiny.normalize_text("I have 2 cats.") == "I have two cats."
    assert tiny.normalize_text("I have 2 cats.", normalize=False) == "I have 2 cats."
    assert tiny._prepare_text("I have 2 cats.", True, False) == "I have two cats."
    with pytest.raises(ValueError):
        tiny.set_language("tlh")
    assert tiny.language == "en"
    tiny.set_language("de-AT")
    assert tiny.language == "de-AT"
    assert tiny.normalize_text("Ich habe 2 Katzen.") == "Ich habe zwei Katzen."
    tiny.set_language("en")


def test_text_language_from_metadata():
    # Same rule as the Rust runtime's `config::text_language`: absent -> default, trimmed, letters /
    # digits / `-` / `_` only; anything else is a format error, not a silent fallback.
    assert text_language_from_metadata({}) == DEFAULT_TEXT_LANGUAGE
    assert text_language_from_metadata({"lang": " de-AT "}) == "de-AT"
    assert text_language_from_metadata({"lang": "zh_Hans"}) == "zh_Hans"
    for bad in ["", "   ", "en US", "en/US", "en.US", "d\u00e9", "en,de"]:
        with pytest.raises(ValueError):
            text_language_from_metadata({"lang": bad})


def test_unsupported_metadata_language_passes_text_through():
    torch.manual_seed(0)
    lm = FlowLM(LMConfig(n_layers=1, head_depth=1))
    dec = VocosDecoder(DecoderConfig(n_low=1, n_high=1))
    m = Linnet(lm, dec, tokenizer=None, lang="xx")  # type: ignore[arg-type]
    assert m.language == "xx" and m.normalizer is None
    assert m.normalize_text("I have 2 cats.") == "I have 2 cats."

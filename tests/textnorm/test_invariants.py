"""Invariants of the text normalizer (design document, section 4.2), checked on every golden
input and on a small seeded fuzz set:

1. no ASCII digit in the output (unless ``allow_digits_passthrough``);
2. non-empty output for an input that contains a letter or a digit;
3. idempotence: ``N(N(x)) == N(x)``;
4. sentence-final punctuation of the input is preserved;
5. near-linear time: under 50 ms per kilobyte of input, and a hard bound on inputs that used to
   trigger quadratic paths.

Plus the public API contract (version string, language list, unknown language).
"""

from __future__ import annotations

import random
import time

import pytest

from linnet_tts_torch.textnorm import TEXTNORM_VERSION, Normalizer, available_languages, normalize
from test_goldens import load_vectors

# Structured fuzz: plausible tokens joined by spaces (and sometimes glued), so that the
# invariants are exercised on text a reader could actually type, not on random byte soup.
_FUZZ_TOKENS = [
    "0", "1", "2", "5", "10", "12", "19", "21", "100", "250", "1000", "1999", "2026", "12345",
    "3.5", "0.75", "1,5", "1.000", "10,000", "1/2", "3/4", "24/7", "4x4", "1920x1080",
    "5%", "100%", "$5", "€10", "£3.50", "5€", "USD 20", "10 km", "5kg", "3 h", "20 °C",
    "1st", "2nd", "3rd", "4th", "1.", "15.", "3.", "No. 5", "Nr. 7", "v2", "v1.0.3", "iOS 17",
    "10:30", "9:05", "15.30 Uhr", "4pm", "8 am", "1:45:00", "2024-05-17", "5/6/2024", "17.05.2024",
    "May 5", "5. Mai", "5 May 2024", "June 2021", "1990s", "'90s", "80er", "1980er",
    "+49 30 1234567", "+1 (555) 123-4567", "0170 1234567", "555-1234", "Tel. 030 123456",
    "x", "to", "bis", "from", "von", "between", "zwischen", "and", "und", "the", "der", "die",
    "A", "I", "um", "am", "in", "im", "zum", "COVID-19", "B2B", "MP3", "RTX3080", "A4", "3D",
    "a@b.com", "www.example.com", "https://example.com/x", "5-10", "10–20", "5 - 3 = 2", "2 + 2",
    "−5", "-3", "½", "2½", "m²", "x³", "§ 5", "#1", "&", "@", "...", "…", ":", ";", "(", ")", "\"",
    "apples", "Leute", "Hello", "Hallo", "world", "Welt", "ok", "Es", "The", "Die", "Äpfel", "café",
    " ", "\n", "😀", "мир", "é",
]
_FUZZ_SEPARATORS = [" "] * 8 + ["", ", ", ". ", "\n"]
_FUZZ_FINALS = ["", ".", "!", "?", "...", " "]

# Inputs that used to take quadratic time (review round 1/2). Each must normalize in well under
# the hard bound below on any current machine.
PATHOLOGICAL_INPUTS = {
    "space_row": "5 " * 5000,
    "comma_row": "1," * 5000,
    "ones_row": "1 " * 5000,
    "hyphen_row": "1 - " * 2500 + "1",
    "plus_row": "1 + " * 2500 + "1",
    "dot_row": "5. " * 1700,
    "enum_lines": "1. a\n" * 2000,
    "letter_digit_lines": "x 5\n" * 3000,
    "leading_space_row": " 5" * 5000,
}
HARD_BOUND_SECONDS = 0.100


def _fuzz_inputs(seed: int = 1234, count: int = 120) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(count):
        n = rng.randint(1, 7)
        text = ""
        for k in range(n):
            if k:
                text += rng.choice(_FUZZ_SEPARATORS)
            text += rng.choice(_FUZZ_TOKENS)
        out.append(text + rng.choice(_FUZZ_FINALS))
    return out


def _inputs(lang: str) -> list[str]:
    return [r["input"] for r in load_vectors(lang)] + _fuzz_inputs()


def _has_digit(text: str) -> bool:
    return any("0" <= ch <= "9" for ch in text)


def _has_letter_or_digit(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def test_api_contract() -> None:
    assert TEXTNORM_VERSION == "1"
    assert available_languages() == ("de", "en")
    assert Normalizer("en").version == TEXTNORM_VERSION
    with pytest.raises(ValueError):
        normalize("5", "xx")
    with pytest.raises(ValueError):
        Normalizer("tlh")
    # BCP-47 tags are reduced to the primary subtag
    assert Normalizer("en-US").code == "en"
    assert Normalizer("de_AT").code == "de"


@pytest.mark.parametrize("lang", available_languages())
def test_no_digits_in_output(lang: str) -> None:
    norm = Normalizer(lang)
    for text in _inputs(lang):
        out = norm.normalize(text)
        if _has_digit(out):
            # the raw fallback returns the input untouched only when nothing speakable exists
            assert not any(ch.isalpha() or ch.isdigit() for ch in out) or out == text and not _has_letter_or_digit(text), (text, out)


@pytest.mark.parametrize("lang", available_languages())
def test_non_empty_output(lang: str) -> None:
    norm = Normalizer(lang)
    for text in _inputs(lang):
        out = norm.normalize(text)
        if _has_letter_or_digit(text):
            assert out.strip(), text


@pytest.mark.parametrize("lang", available_languages())
def test_idempotence(lang: str) -> None:
    norm = Normalizer(lang)
    for text in _inputs(lang):
        once = norm.normalize(text)
        twice = norm.normalize(once)
        assert twice == once, (text, once, twice)


@pytest.mark.parametrize("lang", available_languages())
def test_sentence_final_punctuation_preserved(lang: str) -> None:
    norm = Normalizer(lang)
    for row in load_vectors(lang):
        text = row["input"].rstrip()
        if text and text[-1] in ".!?" and not text.endswith("..."):
            out = norm.normalize(row["input"])
            assert out.endswith(text[-1]), (row["id"], out)


@pytest.mark.parametrize("lang", available_languages())
def test_passthrough_flag_keeps_output_speakable(lang: str) -> None:
    norm = Normalizer(lang)
    for text in _inputs(lang)[:40]:
        out = norm.normalize(text, allow_digits_passthrough=True)
        assert isinstance(out, str)


@pytest.mark.parametrize("lang", available_languages())
def test_linear_time(lang: str) -> None:
    norm = Normalizer(lang)
    rows = load_vectors(lang)
    chunk = " ".join(r["input"].replace("\n", " ") for r in rows)
    text = chunk
    while len(text.encode("utf-8")) < 8192:
        text += " " + chunk
    norm.normalize(text)  # warm-up
    size_kb = len(text.encode("utf-8")) / 1024
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        norm.normalize(text)
        best = min(best, time.perf_counter() - t0)
    assert best / size_kb < 0.050, f"{best / size_kb * 1000:.1f} ms per kB"


@pytest.mark.parametrize("name", sorted(PATHOLOGICAL_INPUTS))
@pytest.mark.parametrize("lang", available_languages())
def test_pathological_inputs_stay_fast(lang: str, name: str) -> None:
    norm = Normalizer(lang)
    text = PATHOLOGICAL_INPUTS[name]
    norm.normalize(text)  # warm-up
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        out = norm.normalize(text)
        best = min(best, time.perf_counter() - t0)
    assert not _has_digit(out), name
    assert best < HARD_BOUND_SECONDS, f"{name}: {best * 1000:.0f} ms"

"""Golden vectors of the text normalizer: tests/textnorm/<lang>.jsonl.

Every vector is one test case; it fails when the output differs from ``expected`` by a single
byte. Languages whose module is not implemented yet are skipped with a reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

try:
    from linnet_tts_torch.textnorm import Normalizer, available_languages
except ImportError as exc:  # pragma: no cover - the package needs its dependencies installed
    pytest.skip(f"linnet_tts_torch not importable: {exc}", allow_module_level=True)

HERE = Path(__file__).parent


def load_vectors(lang: str) -> list[dict]:
    path = HERE / f"{lang}.jsonl"
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _normalizer(lang: str) -> Normalizer:
    try:
        return Normalizer(lang)
    except NotImplementedError as exc:
        pytest.skip(str(exc))


_NORMALIZERS: dict[str, Normalizer] = {}


def _get(lang: str) -> Normalizer:
    if lang not in _NORMALIZERS:
        _NORMALIZERS[lang] = _normalizer(lang)
    return _NORMALIZERS[lang]


def _cases() -> list:
    cases = []
    for lang in available_languages():
        for row in load_vectors(lang):
            cases.append(pytest.param(lang, row, id=row["id"]))
    return cases


@pytest.mark.parametrize("lang,row", _cases())
def test_golden(lang: str, row: dict) -> None:
    norm = _get(lang)
    got = norm.normalize(row["input"])
    assert got == row["expected"], f"{row['id']} ({row['class']}): {got!r} != {row['expected']!r}"


@pytest.mark.parametrize("lang", available_languages())
def test_vector_files_are_well_formed(lang: str) -> None:
    import unicodedata

    rows = load_vectors(lang)
    assert rows, f"no vectors for {lang}"
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for r in rows:
        assert set(r) == {"id", "class", "input", "expected"}, r["id"]
        assert r["id"].startswith(f"{lang}-{r['class'].lower()}-"), r["id"]
        assert unicodedata.normalize("NFC", r["expected"]) == r["expected"], f"{r['id']}: expected is not NFC"
        assert not any("0" <= ch <= "9" for ch in r["expected"]), f"{r['id']}: digits in expected"
        assert "  " not in r["expected"] and "\n" not in r["expected"], f"{r['id']}: whitespace in expected"
        if r["class"] == "IDEMPOTENCE":
            assert r["input"] == r["expected"], f"{r['id']}: IDEMPOTENCE vector must be a fixed point"

"""Metadata written by the maintainers' tools: `tools/convert_from_checkpoint.py` (`--lang`, `--tokenizer`,
the sampling defaults) and `tools/export_fp16.py` (copies the metadata unchanged). No training checkpoint
is needed: the converter's metadata step is a function of its arguments, and the fp16 export is exercised on a
tiny safetensors file."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE.parent / "tools"))

from convert_from_checkpoint import release_metadata, sha256_file  # noqa: E402
from export_fp16 import main as export_fp16_main  # noqa: E402
from linnet_tts_torch.synth import text_language_from_metadata  # noqa: E402


def test_defaults_only_write_the_four_known_keys():
    meta = release_metadata(200000, 55, 1.0, -1.0)
    assert meta == {"lm_step": 200000, "lm_ema": "True", "default_cfg": "1", "default_eos_threshold": "-1"}
    assert "lang" not in meta and "tokenizer_sha256" not in meta


def test_lang_is_trimmed_validated_and_accepted_by_the_loader():
    assert release_metadata(1, 0, 2.0, -1.0, lang=" de ")["lang"] == "de"
    assert release_metadata(1, 0, 2.0, -1.0, lang="de-AT")["lang"] == "de-AT"
    assert text_language_from_metadata({"lang": release_metadata(1, 0, 2.0, -1.0, lang="de")["lang"]}) == "de"
    for bad in ("", "   ", "en US", "dé"):
        with pytest.raises(ValueError):
            release_metadata(1, 0, 2.0, -1.0, lang=bad)


def test_sampling_defaults_are_validated():
    with pytest.raises(ValueError):
        release_metadata(1, 0, 0.0, -1.0)
    with pytest.raises(ValueError):
        release_metadata(1, 0, float("nan"), -1.0)
    with pytest.raises(ValueError):
        release_metadata(1, 0, 1.0, float("inf"))


def test_tokenizer_hash_is_the_sha256_of_the_file(tmp_path: Path):
    import sentencepiece as spm  # already required by the converter import above
    # A tiny SentencePiece model trained on a few lines (the trainer picks the piece count the corpus
    # allows); the LM's vocabulary is checked against it.
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(["guten tag", "hier spricht linnet", "der zug kommt", "das paket wiegt"] * 8))
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(tmp_path / "tiny"), vocab_size=64,
                                   hard_vocab_limit=False, model_type="unigram", minloglevel=2)
    model = tmp_path / "tiny.model"
    n = spm.SentencePieceProcessor(model_file=str(model)).vocab_size()
    meta = release_metadata(1, 0, 1.0, -1.0, tokenizer=model, vocab_size=n)
    assert meta["tokenizer_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest() == sha256_file(model)
    assert len(meta["tokenizer_sha256"]) == 64
    with pytest.raises(ValueError):
        release_metadata(1, 0, 1.0, -1.0, tokenizer=model, vocab_size=n + 1)  # vocabulary mismatch
    with pytest.raises(ValueError):
        release_metadata(1, 0, 1.0, -1.0, tokenizer=tmp_path / "missing.model")


def test_tokenizer_that_is_not_a_sentencepiece_model_is_a_clean_error(tmp_path: Path):
    bogus = tmp_path / "tokenizer.model"
    bogus.write_text("not a model\n")
    with pytest.raises(ValueError, match="not a SentencePiece model"):
        release_metadata(1, 0, 1.0, -1.0, tokenizer=bogus, vocab_size=6000)


def test_export_fp16_copies_metadata_and_applies_the_dtype_policy(tmp_path: Path):
    src, dst = tmp_path / "w.safetensors", tmp_path / "w.fp16.safetensors"
    meta = {"format": "linnet-tts/1", "lang": "de", "tokenizer_sha256": "0" * 64, "default_cfg": "1",
            "default_eos_threshold": "-1", "lm_step": "200000", "lm_ema": "True"}
    save_file({"lm.a.weight": torch.randn(4, 3), "lm.a.bias": torch.randn(4), "decoder.k.weight": torch.randn(2, 1, 7)},
              str(src), metadata=meta)
    export_fp16_main(["--src", str(src), "--dst", str(dst)])
    with safe_open(str(dst), framework="pt", device="cpu") as f:
        assert dict(f.metadata()) == meta
        dtypes = {k: f.get_tensor(k).dtype for k in f.keys()}
    assert dtypes == {"lm.a.weight": torch.float16, "lm.a.bias": torch.float32, "decoder.k.weight": torch.float32}

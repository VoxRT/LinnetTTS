"""Tests of the installed `linnet_tts` wheel against the local model assets."""

import math
import os
import pathlib
import time

import numpy as np
import pytest

import linnet_tts

ASSETS = pathlib.Path(os.environ.get("LINNET_ASSETS", pathlib.Path(__file__).resolve().parents[3] / "local"))
WEIGHTS_FP16 = ASSETS / "linnet-en-35m.fp16.safetensors"
WEIGHTS_FP32 = ASSETS / "linnet-en-35m.safetensors"
TOKENIZER = ASSETS / "tokenizer.model"
VOICE = ASSETS / "voices" / "linnet-en-f1.npy"

pytestmark = pytest.mark.skipif(
    not (WEIGHTS_FP16.exists() and TOKENIZER.exists() and VOICE.exists()),
    reason=f"model assets not found under {ASSETS} (set LINNET_ASSETS)",
)


@pytest.fixture(scope="module")
def model():
    return linnet_tts.Model(WEIGHTS_FP16, TOKENIZER)


@pytest.fixture(scope="module")
def voice(model):
    return model.load_voice(VOICE)


def test_version_and_constants(model):
    assert linnet_tts.__version__
    assert linnet_tts.__textnorm_version__ == "1"
    assert model.sample_rate == 24000
    assert model.samples_per_step == 1920
    assert model.output_delay == 720
    assert model.latent_dim == 48
    assert model.tokenize("Hello there.")


def test_voice_roundtrip(model, voice):
    arr = voice.to_array()
    assert arr.dtype == np.float32 and arr.ndim == 2 and arr.shape[1] == 48
    v2 = linnet_tts.Voice.from_array(arr.astype(np.float64))  # dtype conversion on the way in
    assert v2.frames == voice.frames and v2.dim == 48
    np.testing.assert_array_equal(v2.to_array(), arr)
    a = model.synthesize("Hello there.", voice, seed=3)
    b = model.synthesize("Hello there.", v2, seed=3)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        linnet_tts.Voice.from_array(np.zeros(48, dtype=np.float32))


def test_synthesize_length_is_whole_steps(model, voice):
    session = model.session(voice, seed=0)
    session.prime("Hello there.")
    chunks = list(session)
    frames = session.frames
    audio = model.synthesize("Hello there.", voice, seed=0)
    assert audio.dtype == np.float32
    assert frames >= 1
    assert len(audio) == frames * model.samples_per_step
    # Chunk layout per the streaming contract.
    assert len(chunks) == frames + 1
    assert len(chunks[0]) == model.samples_per_step - model.output_delay
    assert all(len(c) == model.samples_per_step for c in chunks[1:-1])
    assert len(chunks[-1]) == model.output_delay and not chunks[-1].any()


def test_stream_concat_equals_synthesize_bit_exact(model, voice):
    text = "The quick brown fox jumps over the lazy dog."
    offline = model.synthesize(text, voice, temp=0.3, cfg=2.0, seed=7)
    session = model.session(voice, temp=0.3, cfg=2.0, seed=7)
    session.prime(text)
    streamed = np.concatenate([c for c in session])
    assert streamed.shape == offline.shape
    np.testing.assert_array_equal(streamed, offline)
    assert session.finished and session.step() is None


def test_seed_is_deterministic_and_matters(model, voice):
    a = model.synthesize("Hello there.", voice, seed=11)
    b = model.synthesize("Hello there.", voice, seed=11)
    c = model.synthesize("Hello there.", voice, seed=12)
    np.testing.assert_array_equal(a, b)
    assert len(a) != len(c) or not np.array_equal(a, c)
    # temp = 0 is noise free: identical across seeds.
    d0 = model.synthesize("Hello there.", voice, temp=0.0, seed=1)
    d1 = model.synthesize("Hello there.", voice, temp=0.0, seed=2)
    np.testing.assert_array_equal(d0, d1)


def test_fp16_hello_has_sane_level(model, voice):
    audio = model.synthesize("Hello there.", voice)
    assert np.isfinite(audio).all()
    assert np.abs(audio).max() <= 1.5
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    assert rms > 0.02, f"rms {rms:.4f}"
    # Roughly 0.3 .. 3 s for two words.
    assert 0.3 <= len(audio) / model.sample_rate <= 3.0


def test_session_reprime_resets(model, voice):
    session = model.session(voice, seed=5)
    session.prime("First sentence here.")
    first = np.concatenate(list(session))
    session.prime("First sentence here.")
    again = np.concatenate(list(session))
    np.testing.assert_array_equal(first, again)


def test_prepared_voice_is_bit_exact(model, voice):
    """A prepared voice (load_voice prepares; Voice.load does not) gives the same bits
    through synthesize, a session and a re-primed session, and is tied to its model."""
    assert model.is_prepared(voice)
    raw = linnet_tts.Voice.load(VOICE)
    assert not model.is_prepared(raw)
    text = "The meeting starts at nine."
    plain = model.synthesize(text, raw, seed=4)
    np.testing.assert_array_equal(model.synthesize(text, voice, seed=4), plain)
    session = model.session(voice, seed=4)
    session.prime("Hello there.")
    list(session)
    session.prime(text)
    np.testing.assert_array_equal(np.concatenate(list(session)), plain)
    assert model.prepare_voice(raw) is raw and model.is_prepared(raw)
    np.testing.assert_array_equal(model.synthesize(text, raw, seed=4), plain)
    other = linnet_tts.Model(WEIGHTS_FP16, TOKENIZER)
    assert not other.is_prepared(voice)
    np.testing.assert_array_equal(other.synthesize(text, voice, seed=4), plain)


def test_decode_matches_streamed_latents(model, voice):
    session = model.session(voice, seed=2)
    session.prime("Hello there.")
    latents, chunks = [], []
    while True:
        chunk = session.step()
        if chunk is None:
            break
        chunks.append(chunk)
        if not session.finished:
            latents.append(session.latent())
    lat = np.stack(latents)
    assert lat.shape == (session.frames, model.latent_dim)
    offline = model.decode(lat)
    streamed = np.concatenate(chunks)
    assert offline.shape == streamed.shape
    np.testing.assert_allclose(offline, streamed, atol=1e-5)


def test_errors_are_python_exceptions(model):
    with pytest.raises(OSError):
        linnet_tts.Model(ASSETS / "missing.safetensors", TOKENIZER)
    narrow = linnet_tts.Voice.from_array(np.zeros((4, 47), dtype=np.float32))  # wrong width: accepted here...
    with pytest.raises(ValueError):
        model.session(narrow)  # ...rejected by the model
    with pytest.raises(ValueError):
        model.synthesize("x", narrow)
    with pytest.raises(ValueError):
        model.session(model.load_voice(VOICE), max_frames=0)


def _has_digit(s: str) -> bool:
    return any(c.isdigit() for c in s)


def test_normalize_text_and_language(model):
    # v1/v2 weights declare no language: English rules, on by default.
    assert model.language == "en" and model.has_text_normalizer
    assert model.tokenizer_sha256 is None or len(model.tokenizer_sha256) == 64
    spoken = model.normalize_text("Call me at 5 pm")
    assert not _has_digit(spoken) and spoken != "Call me at 5 pm"
    assert model.normalize_text("Call me at 5 pm", normalize=False) == "Call me at 5 pm"
    assert model.normalize_text("Hello there.") == "Hello there."
    assert not _has_digit(model.normalize_text("Call 911 now"))
    assert model.normalize_text("Call 911 now", allow_digits_passthrough=True) == model.normalize_text("Call 911 now")
    # `tokenize` is the raw tokenizer.
    assert model.tokenize("I have 2 cats.") != model.tokenize(model.normalize_text("I have 2 cats."))
    with pytest.raises(ValueError):
        model.set_language("tlh")
    assert model.language == "en"
    try:
        model.set_language("de-AT")
        assert model.language == "de-AT"
        assert model.normalize_text("Ich habe 2 Katzen.") == "Ich habe zwei Katzen."
    finally:
        model.set_language("en")


def test_synthesis_speaks_the_normalized_text(model, voice):
    """Normalization on: the audio equals that of the normalized text passed verbatim with
    normalization off, through synthesize, a session and a re-prime; prime_tokens bypasses it."""
    raw = "I have 2 cats."
    spoken = model.normalize_text(raw)
    assert spoken == "I have two cats."
    kw = dict(seed=3, max_frames=6, threads=1)
    a = model.synthesize(raw, voice, **kw)
    b = model.synthesize(spoken, voice, normalize=False, **kw)
    c = model.synthesize(raw, voice, normalize=False, **kw)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    session = model.session(voice, **kw)
    session.prime(raw)
    np.testing.assert_array_equal(np.concatenate(list(session)), a)
    session.prime_tokens(model.tokenize(raw))  # ids as given: the raw text
    np.testing.assert_array_equal(np.concatenate(list(session)), c)
    session = model.session(voice, normalize=False, **kw)
    session.prime(raw)
    np.testing.assert_array_equal(np.concatenate(list(session)), c)


@pytest.mark.skipif(not WEIGHTS_FP32.exists(), reason="fp32 weights not present")
def test_fp32_and_fp16_agree_closely(voice):
    m16 = linnet_tts.Model(WEIGHTS_FP16, TOKENIZER)
    m32 = linnet_tts.Model(WEIGHTS_FP32, TOKENIZER)
    a = m16.synthesize("Hello there.", voice, temp=0.0)
    b = m32.synthesize("Hello there.", voice, temp=0.0)
    # Same frame count is expected but not guaranteed near the EOS threshold.
    n = min(len(a), len(b))
    assert n > 0
    assert abs(len(a) - len(b)) <= 2 * 1920
    assert np.corrcoef(a[:n].astype(np.float64), b[:n].astype(np.float64))[0, 1] > 0.9


def test_perf_report(model, voice):
    """Not an assertion: prints the synthesis speed of a ~6 s utterance."""
    text = (
        "Lightweight on-device speech synthesis runs comfortably on a single core, "
        "streaming eighty milliseconds of audio per step without any lookahead."
    )
    model.synthesize(text, voice, seed=0)  # warm-up
    t0 = time.perf_counter()
    audio = model.synthesize(text, voice, seed=0)
    dt = time.perf_counter() - t0
    secs = len(audio) / model.sample_rate
    print(f"\nperf: {secs:.2f} s of audio in {dt*1e3:.0f} ms, RTF {100*dt/secs:.1f} %")
    assert secs > 0


def test_defaults_follow_the_weights(model, voice):
    # Omitting cfg / eos_threshold gives the same audio as spelling the weights' declared values
    # out (2.0 / -1.0 for weights without default_cfg / default_eos_threshold, asserted by the
    # runtime's golden test for the v1 weights).
    d_cfg, d_eos = model.default_cfg, model.default_eos_threshold
    assert math.isfinite(d_cfg) and d_cfg > 0 and math.isfinite(d_eos)
    text = "Defaults come from the weights."
    implicit = model.synthesize(text, voice, temp=0.3, seed=11, max_frames=6)
    explicit = model.synthesize(text, voice, temp=0.3, cfg=d_cfg, eos_threshold=d_eos, seed=11, max_frames=6)
    assert np.array_equal(implicit, explicit)
    other = model.synthesize(text, voice, temp=0.3, cfg=2.0 if d_cfg == 1.0 else 1.0, seed=11, max_frames=6)
    assert not np.array_equal(implicit, other)
    with pytest.raises(ValueError):
        model.synthesize(text, voice, cfg=float("inf"), max_frames=2)

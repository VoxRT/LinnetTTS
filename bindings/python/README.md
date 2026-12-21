# linnet-tts (Python)

Python package for the LinnetTTS native runtime: lightweight on-device text-to-speech at 24 kHz, streaming,
fp16 weights, no PyTorch. The extension module is built from the Rust crate `runtime/linnet-tts` with
[maturin](https://www.maturin.rs) (abi3, one wheel per platform for every CPython >= 3.9).

## Install

```sh
pip install linnet-tts soundfile      # soundfile only for writing WAV files in the snippets
```

Wheels on PyPI: manylinux 2.17 x86_64 and aarch64, macOS 11+ on Apple silicon; no Windows, Intel-macOS or source
distribution (build from the repository on other platforms, see "Build"). The model files are not in the
wheel: download a weights release, https://github.com/VoxRT/LinnetTTS/releases/tag/weights-v2 (the fp16 weights,
`tokenizer.model` and a voice `.npy`); weight files that declare their sampling defaults need this version or later. Like the code, they are licensed under Apache-2.0. Source, docs and the streaming
contract: https://github.com/VoxRT/LinnetTTS.

```python
import linnet_tts, soundfile as sf

model = linnet_tts.Model("linnet-en-35m.fp16.safetensors", "tokenizer.model")
voice = model.load_voice("voice.npy")                     # [T, 48] float32 .npy; prepared for the model

audio = model.synthesize("Hello there.", voice, temp=0.3, seed=0)   # cfg and eos_threshold default to the weights' values (model.default_cfg)
sf.write("hello.wav", audio, model.sample_rate)           # float32, 24 kHz

session = model.session(voice, seed=0)
session.prime("Streaming gives the first 50 ms of audio after one step.")
for chunk in session:                                     # 80 ms per LM step
    play(chunk)
```

Text goes through a rule-based normalizer before it is tokenized: numbers, dates, times, money, units and the like are
spelled out in the model's language (`model.language`, from the weight file; `"en"` for the v1 and v2 weights), so
`"The meeting is at 4:30 pm."` is said as written out words. `model.normalize_text(text)` returns what the model will
say; `normalize=False` on `synthesize` / `session` says a text exactly as given (`model.normalize_text(text, normalize=False)`
is then the identity); `allow_digits_passthrough=True` leaves digit runs no rule covered as digits instead of reading them
one by one (a safety valve: the shipped rules cover every digit run, so today it changes nothing);
`model.set_language("de")` switches the rules (BCP-47 tag, `ValueError` for a language without rules);
`Session.prime_tokens` takes token ids as given and never normalizes. `linnet_tts.__textnorm_version__` is the
normalizer's contract version. Rules and examples: `docs/text-normalization.md` in the repository.

`Voice.from_array(np.ndarray)` wraps in-memory `[T, 48]` latents and `Voice.load(path)` reads a file without a model; call
`model.prepare_voice(voice)` on those so that sessions skip the voice part of the prime pass (`load_voice` does it for
you, and therefore runs the model once; `model.is_prepared(voice)` reports whether it was done). With a prepared voice a short sentence primes in 14 ms instead of 67 ms on one
desktop core; a re-primed session keeps the voice too. The chunk sizes follow the streaming contract
(`docs/streaming-contract.md` in the repository): the first chunk is `samples_per_step - output_delay` samples, later ones
`samples_per_step` (1920), the last one `output_delay` (720) zeros, and the concatenation of all chunks is
sample-for-sample identical to `synthesize` with the same parameters and seed.

## Build

```sh
cd bindings/python
maturin build --release                     # wheel in target/wheels/
maturin develop --release                   # or: install into the active venv
```

The release profile uses fat LTO and strips symbols; the wheel is ~0.8 MB (half of it the embedded text-normalizer tables and rules). Runtime dependency: `numpy`.

## Test

With the wheel from PyPI: clone the repository, install `pytest`, and run `pytest bindings/python/tests` from its root (the
tests import the installed `linnet_tts`). The tests need the model assets (gitignored). Point `LINNET_ASSETS` at a directory holding
`linnet-en-35m.fp16.safetensors`, `tokenizer.model` and `voices/linnet-en-f1.npy` (default: `../../local`;
`local/` = the unpacked weights release, see the root README at https://github.com/VoxRT/LinnetTTS):

```sh
uv venv /tmp/linnet-venv && . /tmp/linnet-venv/bin/activate
uv pip install target/wheels/linnet_tts-*.whl pytest
pytest tests
```

A plain `python -m venv /tmp/linnet-venv` followed by `pip install target/wheels/linnet_tts-*.whl pytest` works
just as well where `uv` is not installed.

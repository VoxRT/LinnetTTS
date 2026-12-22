# LinnetTTS

Lightweight on-device text-to-speech with voice cloning, by VoxRT: the model speaks in any voice given to it as a short voice-prompt
latent, streams audio from the first 80 ms step, and runs in real time on a single phone CPU core. Under the hood: an autoregressive
flow LM (1 NFE per frame) over a 25 Hz continuous-latent neural codec with a Vocos-style decoder, ~41M parameters end to end
(31.5M LM + 9.9M decoder), fp16 weights. One model per language, each with its own built-in voices; voice prompts for new voices (cloning from a
recording) are produced by VoxRT's encoder, which is not published: order a voice of your own in
[VoxRT Studio](https://app.voxrt.com/signup?product=linnet) ("Custom voices" below), or [talk to us](https://voxrt.com/try)
about brand voices and other arrangements. Open source under Apache-2.0, weights included ("License" below).

**Languages and voices**

| language | model | weights | built-in voices |
|---|---|---|---|
| English | `linnet-en-35m` | [`weights-v2`](https://github.com/VoxRT/LinnetTTS/releases/tag/weights-v2) · [Hugging Face](https://huggingface.co/VoxRT/linnet-en-35m) | `linnet-en-f1` (female), `linnet-en-m1` (male) |
| German | `linnet-de-35m` | [`weights-de-v1`](https://github.com/VoxRT/LinnetTTS/releases/tag/weights-de-v1) · [Hugging Face](https://huggingface.co/VoxRT/linnet-de-35m) | `linnet-de-f1`, `linnet-de-f2` (female), `linnet-de-m1`, `linnet-de-m2` (male) |

Every voice file works with every model (an English voice speaks German with its own timbre); the runtime reads the language from the
weight file and normalizes the text for it. Details in ["Weights"](#weights) and the model cards.

**Try it:** [live demo that runs in your browser tab](https://voxrt.com/text-to-speech#live-demo) · [demo Space on Hugging Face](https://huggingface.co/spaces/VoxRT/linnet-tts) · [audio samples, and the same sentence from Piper, Kokoro and pocket-tts](https://huggingface.co/VoxRT/linnet-en-35m) · [make a voice of your own in VoxRT Studio](https://app.voxrt.com/signup?product=linnet)

**Contents**

1. [Repository layout](#repository-layout)
2. [License](#license)
3. [Quick start](#quick-start)
4. [Examples](#examples)
5. [Custom voices](#custom-voices)
6. [Text normalization](#text-normalization)
7. [Performance](#performance), with [a comparison against other CPU TTS models](#compared-with-other-cpu-tts-models)
8. [Weights](#weights)
9. [Versioning](#versioning)

## Repository layout

- `python/` — `linnet_tts_torch`: reference model definition and inference in PyTorch (no training code; see `python/README.md`). The on-device Python package `linnet-tts` is built from the Rust runtime in `bindings/python/`.
- `runtime/` — Rust runtime: `linnet-ops` (only the kernels this model uses) and `linnet-tts` (model, streaming session, C API).
- `bindings/` — platform wrappers: Android AAR, iOS Swift package (xcframework), Linux C library and Python wheel. Browser (WASM) is deferred to a later release.
- `build/` — build and packaging scripts.
- `tests/goldens/` — shared golden vectors; Python and Rust must agree on them.
- `docs/` — model card, weight container format, streaming contract, text normalization.

## License

LinnetTTS is open source under the Apache License 2.0 (`LICENSE`): the code, and the weights, tokenizers and built-in
voices of the `linnet-en-35m` releases (`weights-v1`, `weights-v2`; two voices) and of the `linnet-de-35m` release
(`weights-de-v1`; four voices). You may use, modify, fine-tune, convert and redistribute them, in
commercial and closed-source products included, with no license fees payable to VoxRT. When you redistribute them, Apache-2.0
requires you to include the license, mark the files you changed, keep the copyright, patent, trademark and attribution
notices, and pass on the attributions in `NOTICE` (Section 4 of the license; its text governs). No credit in your product's interface is required.
Future weights releases state their own license.

The voice encoder that turns a recording into a voice is not part of the release. Custom voices made in VoxRT Studio come
with their own terms, the [custom voice terms](https://app.voxrt.com/terms#custom-voices): you may ship them in your own
products, commercial ones included; reselling a voice file on its own or letting others generate speech in it needs a
separate agreement.

A request, not a license condition: please do not use the model to impersonate a real person or to pass its output off
as a genuine recording.

The model is called `linnet-en-35m`; the number is a label from the original parameter budget, not an exact count (41.4 M in total:
flow LM 31.5 M including the 3.1 M text table, decoder 9.9 M; 38.4 M outside the 6001×512 text table). The fp16 weights file is 83 MB.

## Quick start

1. **Weights.** Download the archive of the `weights-v2` release (see "Weights" below) and unpack it into `local/` at the
   repository root. The archive has one top-level directory, so strip it:

   ```sh
   mkdir -p local && tar -xzf linnet-en-35m-weights-v2.tar.gz -C local --strip-components=1
   (cd local && sha256sum -c SHA256SUMS)
   ```

   Every test, script and README in this repository assumes this layout:

   ```
   local/linnet-en-35m.fp16.safetensors    runtime weights (what the Rust runtime and the bindings load)
   local/linnet-en-35m.safetensors         fp32 reference weights (PyTorch package, golden tests)
   local/tokenizer.model                   SentencePiece model
   local/voices/linnet-en-f1.npy           built-in voices ([T, 48] float32 .npy); linnet-en-m1.npy as well
   ```

   `local/` is gitignored: nothing you put there is committed.

2. **Rust runtime.** As a dependency: `linnet-tts = { git = "https://github.com/VoxRT/LinnetTTS", tag = "v0.4.0" }` (the crate
   is not on crates.io; see the crate docs with `cargo doc --no-deps` in `runtime/`). The `synth` example takes the weights, the tokenizer, a voice, the text and an output WAV, followed by
   the optional `temp` (0.3), `cfg` (`NaN` = the weights' default), `seed` (0) and `threads` (0 = automatic):

   ```sh
   cd runtime
   cargo run --release --example synth -- ../local/linnet-en-35m.fp16.safetensors ../local/tokenizer.model \
       ../local/voices/linnet-en-f1.npy "Hello from Linnet." hello.wav
   ```

3. **Python wheel** (the Rust runtime as a Python extension, no PyTorch): `pip install linnet-tts soundfile` (`soundfile` only
   for writing the WAV in the snippet), or build it with
   `cd bindings/python && maturin build --release` and install the wheel from `target/wheels/`.

   ```python
   import linnet_tts, soundfile as sf

   model = linnet_tts.Model("local/linnet-en-35m.fp16.safetensors", "local/tokenizer.model")
   voice = model.load_voice("local/voices/linnet-en-f1.npy")
   audio = model.synthesize("Hello from Linnet.", voice, temp=0.3, seed=0)   # np.float32 @ 24 kHz; cfg and the EOS threshold come from the weights
   sf.write("hello.wav", audio, model.sample_rate)
   ```

   Streaming: `session = model.session(voice, seed=0)`, `session.prime(text)`, then iterate `for chunk in session`
   (1920 samples = 80 ms per step; the first chunk is 720 samples shorter, the last one is 720 zeros). `load_voice` prepares the
   voice for the model, so a prime pass runs only the text rows (one desktop core: 14 ms instead of 67 ms for a short
   sentence); a re-primed session keeps the voice too. See `bindings/python/README.md`.

4. **PyTorch reference** (`python/`, fp32, bit-exact against the training-side vectors, not optimised for speed):
   `pip install ./python`.

   ```python
   import soundfile as sf
   from linnet_tts_torch import Linnet

   lin = Linnet.from_files("local/linnet-en-35m.safetensors", "local/tokenizer.model")
   voice = Linnet.load_voice("local/voices/linnet-en-f1.npy")
   wav = lin.synthesize("Hello from Linnet.", voice, temp=0.3)        # torch.float32 [n] @ 24 kHz; cfg from the weights
   sf.write("hello.wav", wav.numpy(), lin.sample_rate)
   ```

   See `python/README.md`.

5. **Platform bindings.** The same model, voice and streaming session on every platform, each with its own README,
   install instructions and sample code:

   - Linux C / C++: [`bindings/linux/`](bindings/linux/README.dist.md), tarball `linnet-tts-<version>-linux-{x86_64,aarch64}.tar.gz`
     on the GitHub release (`.so`, `.a`, header, `synth.c` and `stream.c` examples)
   - Android (Kotlin): [`bindings/android/`](bindings/android/README.md), AAR `linnet-tts-<version>.aar` on the GitHub release,
     sample app in `bindings/android/sample/`
   - iOS (Swift; the xcframework also carries a macOS slice for host builds and tests, not a supported product): [`bindings/ios/`](bindings/ios/README.md), `.package(url: "https://github.com/VoxRT/LinnetTTS.git", from: "0.4.0")`,
     SwiftUI sample in `bindings/ios/Sample/`
   - Python: the wheel above ([`bindings/python/`](bindings/python/README.md)); Rust: the `linnet-tts` crate in `runtime/`

6. **Tests.** With the files in `local/` the Rust, wheel, Android and iOS tests find them on their own;
   `tests/test_ref_goldens.py` needs `LINNET_WEIGHTS` and `LINNET_TOKENIZER` set explicitly (it is skipped otherwise). The
   environment variables redirect the tests to one file each or to a whole directory:

   - `LINNET_WEIGHTS` — fp32 weights for the Rust golden tests (default `local/linnet-en-35m.safetensors`) and, with
     `LINNET_TOKENIZER`, for `tests/test_ref_goldens.py` (no default; the `ref` vectors were recorded with the `weights-v1` LM,
     so point it at the v1 fp32 file, not the v2 file in `local/`)
   - `LINNET_WEIGHTS_FP16` — fp16 weights for the Rust golden tests (default `local/linnet-en-35m.fp16.safetensors`)
   - `LINNET_TOKENIZER` — SentencePiece model (default `local/tokenizer.model`)
   - `LINNET_VOICE` — voice file for the Rust golden tests (default `local/voices/linnet-en-f1.npy`)
   - `LINNET_ASSETS` — directory with all of the above for the wheel, Android and iOS tests (default `local/`)

   `cd runtime && cargo test --release` runs the Rust suite including the golden comparison against `tests/goldens/`
   (a missing input skips a golden test; `cargo test -- --nocapture` shows the `SKIPPED` line);
   `pytest bindings/python/tests` tests the installed wheel; `LINNET_WEIGHTS=<weights-v1>/linnet-en-35m.safetensors
   LINNET_TOKENIZER=local/tokenizer.model pytest tests/test_ref_goldens.py` checks the PyTorch package against
   `tests/goldens/ref` (recorded with the v1 LM; `tests/goldens/ref/README.md`); `python tools/make_goldens.py --weights local/linnet-en-35m.safetensors --tokenizer
   local/tokenizer.model --voice local/voices/linnet-en-f1.npy` regenerates `tests/goldens/{hello,meeting}`.

**German model (`linnet-de-35m`).** The same steps with the archive of the `weights-de-v1` release (see "Weights" below),
unpacked into `local-de/` so that the English and the German files sit side by side (`local-de/` is gitignored as well):

```sh
mkdir -p local-de && tar -xzf linnet-de-35m-weights-v1.tar.gz -C local-de --strip-components=1
(cd local-de && sha256sum -c SHA256SUMS)
```

```
local-de/linnet-de-35m.fp16.safetensors    runtime weights (what the Rust runtime and the bindings load)
local-de/linnet-de-35m.safetensors         fp32 reference weights (PyTorch package)
local-de/tokenizer.model                   German SentencePiece model (not interchangeable with the English one)
local-de/voices/linnet-de-f1.npy           built-in voices ([T, 48] float32 .npy); linnet-de-f2.npy, linnet-de-m1.npy, linnet-de-m2.npy as well
```

The weight file declares `lang: de`, so the runtime (0.4.0 or later) normalizes German text without any setting; the same
calls as above, with the German files and a German sentence:

```sh
cd runtime
cargo run --release --example synth -- ../local-de/linnet-de-35m.fp16.safetensors ../local-de/tokenizer.model \
    ../local-de/voices/linnet-de-f1.npy "Guten Tag, hier spricht Linnet." hallo.wav
```

```python
import linnet_tts, soundfile as sf

model = linnet_tts.Model("local-de/linnet-de-35m.fp16.safetensors", "local-de/tokenizer.model")
voice = model.load_voice("local-de/voices/linnet-de-f1.npy")
audio = model.synthesize("Guten Tag, hier spricht Linnet.", voice, temp=0.3, seed=0)   # np.float32 @ 24 kHz; cfg and the EOS threshold come from the weights
sf.write("hallo.wav", audio, model.sample_rate)
```

```python
import soundfile as sf
from linnet_tts_torch import Linnet

lin = Linnet.from_files("local-de/linnet-de-35m.safetensors", "local-de/tokenizer.model")
voice = Linnet.load_voice("local-de/voices/linnet-de-f1.npy")
wav = lin.synthesize("Guten Tag, hier spricht Linnet.", voice, temp=0.3)        # torch.float32 [n] @ 24 kHz; cfg from the weights
sf.write("hallo.wav", wav.numpy(), lin.sample_rate)
```

## Examples

Four utterances made with the `weights-v1` release and its default parameters (`temp` 0.3, `cfg` 2.0, `seed` 0); the
files are in `examples/audio/` together with the command that reproduces them.

| voice | text | audio |
|---|---|---|
| `linnet-en-f1` | Good morning, and welcome back. The meeting starts at nine, and the coffee is already on the table. | [linnet-en-f1_plain.wav](examples/audio/linnet-en-f1_plain.wav) |
| `linnet-en-f1` | There are 24 students in room 12, and the class starts at 9:30. | [linnet-en-f1_numbers.wav](examples/audio/linnet-en-f1_numbers.wav) |
| `linnet-en-m1` | Good morning, and welcome back. The meeting starts at nine, and the coffee is already on the table. | [linnet-en-m1_plain.wav](examples/audio/linnet-en-m1_plain.wav) |
| `linnet-en-m1` | There are 24 students in room 12, and the class starts at 9:30. | [linnet-en-m1_numbers.wav](examples/audio/linnet-en-m1_numbers.wav) |

These four were made with runtime 0.1, which passed the digits to the model as written. Since 0.4.0 the runtime
normalizes the text first ("Text normalization" below), so the second sentence is spoken from
"There are twenty four students in room twelve, and the class starts at nine thirty." and the audio differs from the file above.

## Custom voices

The built-in voices are free. A voice of your own is made in [VoxRT Studio](https://app.voxrt.com/signup?product=linnet), VoxRT's web
service, because the voice encoder (the part that turns a recording into the voice-prompt latent) is not published and runs on our
side. The runtime stays on-device: the voice file you get back is loaded like the built-in ones.

- **From a recording.** Upload 10 seconds to 2 minutes of one speaker in any English accent, recorded in a quiet room, in any
  common audio format, and pick the 3–10 seconds that become the voice (5–8 seconds of clean speech works best). Without a
  recording, choose an accent, age and tone and describe the voice in words.
- **Hear it first.** The voice is usually ready within a couple of minutes and reads ten test phrases. Try another part of the
  recording or regenerate; you pay only when you are happy with it.
- **What you get.** A voice file (`your_voice.npy`, the same `[T, 48]` format as the built-in voices) that every binding loads in
  place of a built-in voice (`load_voice` / `loadVoice`), plus the recording segment it was made from. The voice may ship in your
  products, commercial ones included, under the [custom voice terms](https://app.voxrt.com/terms#custom-voices).
- **Price.** A one-time price per voice, shown in Studio before you order; no per-character, per-user or per-device fees. Brand
  voices, other languages and wider licensing are scoped per project: [talk to us](https://voxrt.com/try).
- **Consent.** Clone only your own voice or a voice you have the speaker's written consent to clone, confirmed when you upload.
  Described voices must not imitate a real, identifiable person.

More: [voxrt.com/text-to-speech](https://voxrt.com/text-to-speech) and the [Studio documentation](https://voxrt.com/docs/linnet-tts).

## Text normalization

Since 0.4.0 every text entry point (Rust `Session::prime` / `synthesize`, C `linnet_session_prime` / `linnet_synthesize`, and the Python,
Kotlin and Swift wrappers) runs the text through a rule-based normalizer before tokenizing it: cardinals, ordinals,
decimals, percentages, money, measures, dates, times, years, telephone numbers, digit strings, version numbers,
identifiers, ranges, symbols and addresses become words; markup, emoji and text in other scripts are removed; a text
without any of these is unchanged. The language comes from the weight file (`lang` in its metadata; English for the
v1 and v2 weights) and can be switched per model (`set_text_language` / `set_language` / `setLanguage`; English and
German rules ship). `normalize_text` returns what the model will say; the `normalize` parameter (on by default) turns
the normalizer off for a text you want spoken exactly as given, and `allow_digits_passthrough` leaves digit runs no
rule covered as digits instead of reading them digit by digit (a safety valve: the shipped English and German rules
cover every digit run, so today it changes nothing). Rules, examples per language, the data tables and how to
add a language: [`docs/text-normalization.md`](docs/text-normalization.md).

```python
model.normalize_text("The meeting is at 4:30 pm on May 12, 2026.")
# 'The meeting is at four thirty P M on May twelfth, twenty twenty six.'
model.synthesize("Hello there.", voice, normalize=False)      # exactly the text, no rules applied
```

## Performance

Rust runtime, fp16 weights, one step = 80 ms of audio (an LM step plus two decoder frames). Measured without real-time pacing.
On a given platform the audio is bit-identical for every thread count and across runs. Across CPU architectures and C libraries
(x86-64 AVX2, Apple silicon, Android NEON, Raspberry Pi) the samples differ slightly, below 2e-3 absolute (SNR above 60 dB,
inaudible), so the MD5 of the reference synthesis in the weights release (`MANIFEST.json`, `reference_md5`) is reproduced
only by x86-64 builds; use it as a check there.

| device | threads | per step | real-time factor |
|---|---|---|---|
| Apple M5 (macOS) | 1 | 3.3 ms | 4 % |
| iPhone 13 Pro Max, A15 | 1 (auto) / 2 | 5.5 / 4.6 ms | 7 / 6 % |
| iPhone 11, A13 | 1 (auto) | 6.7–7.1 ms | 8–9 % |
| desktop x86-64 (Core i9-13900K), AVX2 | 1 / 4 (auto) | 7.0–7.4 / 2.5 ms | 9 / 3 % |
| Snapdragon 662 (Redmi 9T), Cortex-A73 | 1 / 4 (auto) | 42.4 / 14.3 ms | 53 / 18 % |
| Raspberry Pi Zero 2 W, Cortex-A53 1 GHz | 1 / 4 (auto) | 158 / 59–60 ms | 198 / 75 % |

Real-time factor = mean step time / 80 ms (the sentence-level figures in the binding READMEs also include the prime pass).
First audio = the prime pass plus one step. With the whole prefix in every prime pass (the 0.1.x runtime) it arrived
50–130 ms after the text on the phones and about 250 ms in the Android sample app on the Snapdragon 662. With a prepared
voice (0.2: every binding's `loadVoice` / `load_voice` does it, C `linnet_voice_prepare`) the prime pass runs only the text
rows, and a re-primed session keeps the voice too. Same 44-character sentence: one Core i9 core, prime 14 ms instead of 67 ms,
first audio 22 ms instead of 75 ms; Apple M5, one core, prime 7 ms (first audio about 10 ms, measured prime plus the
3.3 ms step); iPhone 13 Pro Max sample app, one thread, prime 29 ms and first chunk 38 ms instead of 79 / 85 ms; iPhone 11,
first chunk 38–45 ms instead of 107–116 ms; Android
sample app on the Snapdragon 662, four threads, prime 73–77 ms and first chunk 89–92 ms warm (first utterance after
launch: prime 96 ms, first chunk 153 ms) instead of about 250 ms. From there to the first sample at the speaker the
platforms add their own output latency: about 105–110 ms on the iPhones and 65–110 ms on the Snapdragon 662 with the audio
route already open, more when the first chunk has to open it; from a cold process launch with the files in the OS cache,
tap to first sound is about 0.4–0.5 s on the iPhone 11 (the binding READMEs, "Playback timing"). Peak memory is
about 160 MB on Linux. Details, the in-app numbers and the effect of playback pacing: `docs/model-card.md`
("Performance") and `bindings/README.md` ("Threads", "Playback and step time").

### Compared with other CPU TTS models

Same machine (i9-13900K, one performance core per thread), each model through its published Python package, three English
texts, median of three runs. RTF = generation time / audio duration, including text processing and the prime pass. Method,
versions and the reproduction script: `docs/benchmarks.md`, `tools/bench_cpu_tts.py`. Speed only, on English text; quality is not measured here. Linnet ships one model per language (English `linnet-en-35m`, measured here, and German `linnet-de-35m`); Kokoro serves eight languages from the one model measured, pocket-tts and Piper ship one model per language (their English models are measured).
File sizes are decimal megabytes (10^6 bytes), as in the weights table below.

| model | languages | params | weights | cloning | streaming | RTF, 1 thread | RTF, 4 threads | first audio (short / long text) | peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| Linnet `linnet-en-35m` (fp16, Rust; 0.1.1, voice re-read in every prime, see "Performance" for 0.2) | English | 41 M | 83 MB | yes | every 80 ms | 10.6 % | 3.4 % | 87 / 133 ms | 187 MB |
| pocket-tts 4.0.1 (PyTorch) | English (7 languages, one model each) | 100 M | 236 MB | yes | every 80 ms | 23.8 % (2 cores) | 24.1 % | 71 / 82 ms | 968 MB |
| Kokoro-82M (ONNX fp32) | 8 languages in one model | 81 M | 354 MB | no | no | 51.7 % | 17.2 % | 1.5 / 9.6 s | 1246 MB |
| Piper `en_US-ljspeech-medium` (ONNX) | English (one model per voice, many languages) | 16 M | 64 MB | no | per sentence | 5.8 % | 2.1 % | 180 / 283 ms | 503 MB |
| Piper `en_US-ljspeech-high` (ONNX) | English (one model per voice, many languages) | 28 M | 114 MB | no | per sentence | 42.5 % | 12.4 % | 1.4 / 2.1 s | 639 MB |

## Weights

Model weights are not in this repository and are not bundled in any package. Download them from the GitHub release
`weights-v2` of https://github.com/VoxRT/LinnetTTS (mirror: https://huggingface.co/VoxRT/linnet-en-35m; if Linnet is useful
to you, a like on that page helps others find it):

| file | purpose |
|---|---|
| `linnet-en-35m-weights-v2.tar.gz` | everything below in one archive with the directory layout (`voices/` inside); unpack and run `sha256sum -c SHA256SUMS` |
| `linnet-en-35m.fp16.safetensors` | runtime weights (fp16 matrices, 83 MB = 83 075 668 bytes); what the Rust runtime and every binding load |
| `linnet-en-35m.safetensors` | fp32 reference weights (166 MB) for `linnet_tts_torch` and the golden tests |
| `tokenizer.model` | SentencePiece model |
| `voices/<name>.npy` | built-in voices: float32 `[T, 48]` voice-prompt latents (attached to the release as `linnet-en-f1.npy`, `linnet-en-m1.npy`; put them under `local/voices/`) |
| `SHA256SUMS` | checksums of the files above; verify with `sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c`) before use |
| `MANIFEST.json` | contents, sizes and hashes of the files, the metadata of the weight headers, and the x86-64 reference synthesis (text, parameters, MD5) |
| `LICENSE`, `NOTICE`, `model-card.md` | license, attribution notice and model card of the weights |
| previous release: `weights-v1` | the October 2026 model (`cfg` 2.0 at run time); the files that runtimes 0.1.0–0.2.1 use |

The runtime needs three files: the fp16 weights, `tokenizer.model` and one voice `.npy`. Check `SHA256SUMS` after
downloading. The weights are licensed under Apache-2.0, like the code ("License" above).
The weight container is documented in `docs/weights-format.md`.

**Languages.** One model per language, all on the same runtime and in the same container. English: `linnet-en-35m`, release
`weights-v2` (the table above). German: `linnet-de-35m`, release `weights-de-v1` of the same repository (mirror:
https://huggingface.co/VoxRT/linnet-de-35m; model card `docs/model-card-de.md`): the archive `linnet-de-35m-weights-v1.tar.gz`
has the same layout as the English one (`linnet-de-35m.fp16.safetensors`, `linnet-de-35m.safetensors`, its own `tokenizer.model`,
`voices/` with the four built-in voices `linnet-de-f1`, `linnet-de-f2`, `linnet-de-m1`, `linnet-de-m2`, `SHA256SUMS`, `MANIFEST.json`,
`LICENSE`, `NOTICE`, `model-card.md`) and the same codec decoder; unpack it into `local-de/` as shown in "Quick start". It needs
LinnetTTS 0.4.0 or later. The weight file's `lang` metadata picks the text normalizer, so the
German model normalizes German without any setting. The tokenizer differs per language, which is why every weights archive carries
its own `tokenizer.model`: load a model with the tokenizer from its own archive (the file records the tokenizer's hash, and the
runtime and the PyTorch package refuse a mismatch). Voice files work with both models.

**Runtime versions.** `weights-v2` needs LinnetTTS 0.3.0 or later: its weight file declares `default_cfg` 1.0 (guidance is
distilled into the model, one trunk pass per step) and `default_eos_threshold` -1.0 (`docs/weights-format.md`), and older
runtimes do not read the keys and apply their constant `cfg` 2.0 on top of the distilled guidance. `weights-v1` carries no
defaults and works with every runtime version, 0.3.0 included (the runtime falls back to 2.0 / -1.0, bit for bit as before).

## Versioning

Code releases are tagged `vX.Y.Z` (one version for the crates, the wheel, the AAR and the Swift package; see
`CHANGELOG.md`); weights releases are tagged `weights-vN` (English) and `weights-de-vN` (German); the weights container format is `linnet-tts/1`.

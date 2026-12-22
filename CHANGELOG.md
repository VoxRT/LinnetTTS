# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).
Code releases are tagged `vX.Y.Z`; model weights are released separately as `weights-vN` (English) and `weights-de-vN` (German) (see `README.md`, "Weights").

## [0.4.0] - 2026-12-21

### Added

- Weights tooling for a second language: `tools/convert_from_checkpoint.py` gains `--lang` and `--tokenizer` (writes `lang` and
  `tokenizer_sha256` to the metadata), `build/make_weights_release.sh` gains `--model-name` and `--model-card`, so that one script packs
  either model (`docs/weights-format.md`, "Producing a weight file"; `build/README.md`). The `synth` examples print the language and the
  spoken form of the text.
- Text normalization in the synthesis path. Every text entry point (`Session::prime` and the `synthesize*` calls, and so
  every binding) runs the text through a rule-based normalizer for the model's language before tokenizing it: cardinals,
  ordinals, decimals, percentages, money, measures, dates, times, years, telephone numbers, digit strings, version
  numbers, identifiers, ranges, symbols and e-mail / web addresses are spelled out as words; markup, emoji and text in
  other scripts are removed. Rules exist for English and German, driven by data tables
  (`python/linnet_tts_torch/textnorm/data/<lang>/{patterns,lexicon}.json`) that the runtime embeds; the Python package is
  the reference, the Rust runtime a function-by-function port, and both reproduce the same golden vectors byte for byte
  (`tests/textnorm/*.jsonl`; `tools/textnorm_diff.py` is the differential test). On by default. Two new sampling
  parameters: `normalize` (default on) and `allow_digits_passthrough` (default off: digit runs no rule covered are read
  digit by digit, so the tokenized text never contains a digit; the flag affects only such runs, and the shipped rules
  leave none, so it is a safety valve for a rule set that does). The language comes from the weight file (`lang` in the
  metadata, English when absent, as in `weights-v1` and `weights-v2`) and can be overridden per model; an unknown
  language is rejected and changes nothing, so synthesis itself never fails on the language. Names: Rust
  `SynthParams { normalize, allow_digits_passthrough }`, `Linnet::text_language` / `set_text_language` /
  `normalize_text`, `linnet_tts::TEXTNORM_VERSION`, `textnorm::{Normalizer, normalize, available_languages}`; C
  `linnet_params.normalize` / `.allow_digits_passthrough`, `linnet_model_language`, `linnet_model_set_language`,
  `linnet_normalize_text`, `linnet_textnorm_version`; Python `normalize=` / `allow_digits_passthrough=` on
  `synthesize` and `session`, `Model.language`, `set_language`, `normalize_text`, `has_text_normalizer`,
  `linnet_tts.__textnorm_version__`; Kotlin `SynthParams(normalize, allowDigitsPassthrough)`, `LinnetModel.language`,
  `setLanguage`, `normalizeText`, `LinnetModel.textnormVersion`; Swift `SynthParams(normalize:allowDigitsPassthrough:)`,
  `LinnetModel.language`, `setLanguage(_:)`, `normalizeText(_:params:)`, `LinnetModel.textnormVersion`; PyTorch package
  `Linnet.language`, `set_language`, `normalize_text`, `normalize=` / `allow_digits_passthrough=` on `generate` and
  `stream`, `linnet_tts_torch.textnorm`. The runtime's `textnorm` example is a line filter over the normalizer; the C
  `synth.c` example prints the spoken form and takes `--raw`. User guide: `docs/text-normalization.md`.
- Weights metadata keys `lang` (BCP-47 tag of the training text; picks the normalizer) and `tokenizer_sha256` (hash of
  the SentencePiece model the weights were trained with; the runtime and the PyTorch package refuse a mismatching
  tokenizer at load, the value is kept as `ModelConfig::tokenizer_sha256`). Both optional; `docs/weights-format.md`.

### Changed

- Synthesis input is normalized unless `normalize` is off, so a text with digits, symbols or unit abbreviations is now
  spoken as words and produces different audio than in 0.3.0 (standalone words and abbreviations such as `Dr.` or
  `No.` stay as written; letters that belong to a number span, such as units, currency codes and am/pm, are spoken
  out); a text without them is unchanged, bit for bit (the golden vectors `tests/goldens/{hello,meeting,ref}` hold).
  To say exactly a text of your own, pass it with `normalize` off;
  `Session::prime_tokens` (Python `Session.prime_tokens`) takes token ids as given and never normalizes. Whitespace runs
  and line breaks collapse to one space, and markup, emoji and letters of non-Latin scripts are dropped: that is the
  normalizer's sanitizer stage, and it runs whenever `normalize` is on (a text with nothing speakable left, such as one
  entirely in another script, is passed through untouched; with `normalize` off nothing is touched). `Linnet::tokenize` /
  `Model.tokenize` / `LinnetModel.tokenize` stay the raw tokenizer.
- C: `linnet_params` has two new trailing fields, so 0.4.0 is not binary-compatible with programs built against the 0.3.x
  header: rebuild against the 0.4.0 header, and always fill the struct with `linnet_default_params()` before changing
  fields (a struct zero-initialised by hand would switch the normalizer off). Kotlin: `SynthParams` has two new constructor
  parameters, which changes the JVM signature of the data class (source compatible; recompile against 0.4.0). Swift and
  SwiftPM: the binary target of this version is required, the 0.3.x xcframework lacks `linnet_normalize_text` and the
  new fields. The libraries grow by a few hundred kilobytes for the embedded tables and rules (the wheel from about 0.5 MB to about 0.8 MB).
- Model card and READMEs: the "write numbers as words before synthesis" advice is replaced by the normalizer; the
  known-limitation entry of 0.1.0 is superseded.

### Weights

- `linnet-de-35m` v1, the first German model, is published as the GitHub release `weights-de-v1` (Hugging Face mirror
  `VoxRT/linnet-de-35m`) together with this version. Same architecture, size and codec decoder as `linnet-en-35m` v2; the flow LM is
  distilled from a larger teacher trained on German data, with classifier-free guidance folded into the model: the file declares
  `default_cfg` 1.0 and `default_eos_threshold` -1.0, so the runtime does one trunk pass per step by default. The archive carries its
  own German `tokenizer.model`; the weight file declares `lang: de`, which selects the German text normalizer, and `tokenizer_sha256`,
  the hash of that tokenizer. Four built-in voices: `linnet-de-f1`, `linnet-de-f2`, `linnet-de-m1`, `linnet-de-m2`. Requires runtime
  0.4.0 or later. Model card: `docs/model-card-de.md`.
- `linnet-en-35m` v2 is published as the GitHub release `weights-v2` (Hugging Face mirror updated in place; the v1 files stay at
  the `weights-v1` revision). The flow LM is distilled from a larger teacher trained on the same data, with classifier-free guidance folded
  into the model: the file declares `default_cfg` 1.0 and `default_eos_threshold` -1.0, so runtime 0.3.0 does one trunk pass per step
  by default. The codec decoder, tokenizer and built-in voices are unchanged. Requires runtime 0.3.0 or later. The golden vectors
  `tests/goldens/hello` and `tests/goldens/meeting` are regenerated from v2 (`tests/goldens/ref` is unchanged).

## [0.3.0] - 2026-12-07

### Added

- Weight files can declare their sampling defaults in the metadata: `default_cfg` and `default_eos_threshold`
  (`docs/weights-format.md`). The runtime reads them (`ModelConfig::default_cfg` / `default_eos_threshold`,
  `Linnet::default_params`), so do the bindings (`default_cfg` / `default_eos_threshold` on the Python model,
  `defaultCfg` / `defaultEosThreshold` in Kotlin and Swift, `linnet_default_params()` in C) and the PyTorch package.
  `tools/convert_from_checkpoint.py` writes them (`--default-cfg`, `--default-eos-threshold`). Files without the keys,
  such as `weights-v1`, keep behaving as before (2.0 / -1.0).

### Changed

- `cfg` and `eos_threshold` are optional everywhere and default to the weights' values instead of the constants
  2.0 / -1.0: Rust `SynthParams::default()` carries `NaN` for both until the session resolves them (explicit finite
  values are kept; non-finite explicit values are rejected), Python `cfg=None` / `eos_threshold=None`, Kotlin and Swift
  `null` / `nil`, C `NAN` in `linnet_params` or a `NULL` pointer. For the v1 weights nothing changes; a model with
  guidance baked in declares `default_cfg` 1.0 and then runs one trunk pass per step unless the caller asks otherwise.
  The examples (Rust, C, Python, Kotlin, Swift) and READMEs no longer spell `cfg=2.0` out. Kotlin: `SynthParams.cfg` and
  `eosThreshold` became nullable, which changes the JVM signature of the data class (source compatible; recompile
  against 0.3.0). Swift and SwiftPM: the binary target of this version is required, the 0.2.x xcframework lacks
  `linnet_default_params`.
- `build/make_weights_release.sh` records the reference audio at the weights' own `default_cfg` unless `--cfg` is given,
  and from `--version 2` on requires the weight file to declare `default_cfg` / `default_eos_threshold`.

### Weights

- `weights-v1` is unchanged and works with this release exactly as before. Weight files that declare sampling defaults
  (the first will be `weights-v2`) need 0.3.0 or later: an older runtime does not read the keys and applies its constant
  `cfg` 2.0 on top of guidance that is already folded into such a model.

## [0.2.1] - 2026-12-01

### Changed

- License: the weights, tokenizer and built-in voices of the `linnet-en-35m` release are licensed under Apache-2.0, like
  the code. `WEIGHTS_LICENSE.md` and `WEIGHTS_PERMISSIONS.md` are removed; weights releases ship `LICENSE` and `NOTICE`
  (`build/make_weights_release.sh`). Custom voices from VoxRT Studio come with their own terms
  (https://app.voxrt.com/terms#custom-voices).
- Model card: the codec training-data table lists the crowdsourced Latin American Spanish set again (it is in the
  training manifest of the released codec; the codec total is 5 612 hours), and the licence wording follows the Apache-2.0
  release. The `weights-v1` release and its Hugging Face mirror were repackaged with `LICENSE` and `NOTICE` in place of
  `WEIGHTS_LICENSE.md`; the weight files are unchanged.
- No code changes; this release refreshes the package descriptions (PyPI, Maven, SwiftPM) with the new licence.

## [0.2.0] - 2026-11-10

### Added

- Cached voice state: the trunk state of the voice prefix is computed once per voice and model and reused, so a prime
  pass runs only the text rows. A session keeps the voice from its first prime on (re-priming is cheaper), and a
  *prepared voice* gives new sessions the same head start: Rust `Linnet::voice_state` + `Session::with_voice_state`
  (+ `Linnet::synthesize_with_state`, `Session::collect`, `Session::voice_kept`), C `linnet_voice_prepare` /
  `linnet_voice_is_prepared`, Python `Model.prepare_voice` / `is_prepared`, Kotlin `LinnetModel.prepare` / `isPrepared`,
  Swift `LinnetModel.prepare(voice:)` / `isPrepared(voice:)`; `load_voice` / `loadVoice` / `voiceFromNpy` prepare the
  voice they return. New public types and methods in Rust: `VoiceState` (`frames`, `dim`, `prefix_len`, `is_for`),
  `FlowLm::build_voice_rows` / `build_text_rows`, `TrunkState::truncate` / `grow`. The audio is bit-identical to a full
  prime pass, hence to 0.1.x (the golden vectors are unchanged; `kept_voice_prefix_is_bit_exact` in
  `runtime/linnet-tts/tests/golden.rs` checks fp16 and fp32, with and without guidance, one and four threads). One Core
  i9 core, 44-character sentence: prime 14 ms instead of 67 ms, first audio 22 ms instead of 75 ms; preparation 66 ms
  once per voice, about 2 MB per voice in memory. Behaviour change for existing users: `load_voice` / `loadVoice` /
  `voiceFromNpy` now run one prime pass over the voice (tens of milliseconds, off the main thread like the model load)
  and can fail for that reason; `Voice.load` plus an explicit `prepare` keeps the old split.
- `stream.c` prepares the voice and prints the preparation time; the sample apps log the weights and voice load times
  separately.
- `bindings/ios/device-smoke.sh` passes the sample's arguments after `--` (devicectl took `-autospeak` as its own
  flag and the launches failed silently) and keeps the continuation lines of the app's log.
- `WEIGHTS_PERMISSIONS.md`: written permissions under Section 15.2 of the weights license, starting with one that lets a
  product store a prepared voice state on its own device or server.

### Fixed

- Android `AudioTrackPlayer` played nothing on a Snapdragon 662 (Redmi 9T) and most likely on other Qualcomm devices:
  its 8 s track buffer made the audio policy route the track to a "direct PCM" output that waits for the whole buffer
  to fill, so a short utterance never started and `drain()` returned after its 150 ms no-progress timeout (the 0.1.1
  `drain()` change was a symptom of this). The track is now about 160 ms, asks for the low-latency performance mode
  and runs on the mixer's fast path; the 8 s queue lives in the player and is fed by a thread, so `write()` still
  returns without pacing the synthesis. Consequences for callers: `write()` copies the chunk (the caller may reuse
  its buffer at once); a failure of the track surfaces at the next `write()` or `drain()` as an `IllegalStateException`
  with the original error as its cause, rather than from the `write()` that hit it; `write()` after `close()` throws;
  `stopNow()` pauses the track at once and the feeder thread flushes it.

### Changed

- `AudioTrackPlayer.timing` / `LinnetPlayer.timing` report when the first chunk reached the output (onset, first
  chunk fully played), and `prewarm()` opens the output route before the first chunk; the sample apps take
  `prewarm` (Android: intent extras `autospeak`, `prewarm`, `repeat`; iOS: `-prewarm`) and log the figures.
- Python extension built on pyo3 0.30 (was 0.22.6, the version of three Dependabot advisories that the extension did not
  exercise; issue #2). Same API, same `abi3-py39` wheel; the extension releases the GIL around `load`, `load_voice`,
  `prepare_voice`, `prime`, `step`, `synthesize` and `decode`, as 0.1 did for the calls that existed.

## [0.1.1] - 2026-11-04

### Fixed

- C API: every argument error sets the message of `linnet_last_error`; the header states where a voice's width is validated.
- Linux examples: `wav.h` converts float to 16-bit PCM exactly like the runtime's `synth` example (round half away from zero),
  so the C examples reproduce the reference MD5 of the weights release on x86-64.
- Android `AudioTrackPlayer.drain()` returned only at its deadline on devices whose playback head never reports the last frame;
  it now returns as soon as the head stops advancing.
- PyTorch package: blank text, `max_frames < 1`, negative `temp` and a voice of the wrong width raise `ValueError` (same rules
  as the wheel); the wheel raises `ValueError` for negative `threads`.
- Documentation after an outside-developer pass over every channel: how to depend on the Rust crate, `soundfile` in the
  Python snippets, seeds not portable between the wheel and the PyTorch package, fp32-only parity tolerances, rpath for
  hand-linked C programs, iOS device-build prerequisites and the Swift package tests' binary target, Android first-run
  notes, and an honest statement on cross-architecture output: bit-identical per platform, below 2e-3 across
  x86-64 / Apple / Android / Raspberry Pi (the reference MD5 holds on x86-64).
- A stale prebuilt `_native.abi3.so` is no longer tracked in `bindings/python/`.

## [0.1.0] - 2026-11-04

First public release of LinnetTTS: lightweight on-device English text-to-speech (flow LM over a 25 Hz continuous-latent
codec with a Vocos-style decoder, ~41M parameters, 24 kHz, streaming).

### Added

- `python/` — `linnet_tts_torch`, the reference model definition and inference in PyTorch (no training code). Bit-exact
  against the training-side reference vectors in `tests/goldens/ref` (`tests/test_ref_goldens.py`).
- `runtime/` — Rust runtime. `linnet-ops`: the kernels this model uses, scalar reference plus aarch64 NEON, x86_64 AVX2+FMA
  and WASM SIMD128 fast paths, selected at run time on x86_64. `linnet-tts`: loader for the `linnet-tts/1` safetensors
  container (fp16 weight matrices, fp32 accumulation), SentencePiece tokenizer, streaming `Session` (one LM step = 80 ms =
  1920 samples; the chunks concatenate bit-for-bit to the offline result), C API (`include/linnet_tts.h`), and a persistent
  worker pool whose audio output is bit-identical for every thread count.
- `bindings/linux/` — C distribution `linnet-tts-<version>-linux-{x86_64,aarch64}.tar.gz` (`.so`, `.a`, header, examples).
- `bindings/python/` — wheel `linnet-tts` (import `linnet_tts`; abi3, CPython >= 3.9, NumPy in and out, GIL released).
- `bindings/android/` — AAR `com.voxrt.linnet:linnet-tts` (Kotlin API, JNI in Rust, arm64-v8a + x86_64, minSdk 24,
  `AudioTrackPlayer`) and a sample app (package registry publishing follows the first tagged release; see
  `build/README.md`).
- `bindings/ios/` — Swift package `LinnetTTS` over a static `LinnetTTS.xcframework` (ios-arm64, simulator arm64 + x86_64,
  macos-arm64 for host tests; iOS 15 / macOS 12), `LinnetPlayer`, a SwiftUI sample app and XCTests (package
  registry publishing follows the first tagged release; see `build/README.md`).
- `docs/` — model card, weight container format (`linnet-tts/1`), streaming contract. Golden vectors in `tests/goldens/`
  shared by the Python package and the Rust runtime.
- `build/` — `set_version.sh` (one version for every package), `make_weights_release.sh` (assembles and checks a weights
  release directory), git hooks; GitHub Actions workflows for CI and tagged releases.

### Weights

- `linnet-en-35m` v1 (fp16 runtime file, fp32 reference file, tokenizer, built-in voices) is published separately as the
  GitHub release `weights-v1` with a Hugging Face mirror, under the Linnet Weights License (`WEIGHTS_LICENSE.md`).
  No weights are bundled in any package.

### Known limitations

- English only; other languages produce garbage.
- No text normalisation inside the model: write numbers, dates, currencies and similar as words before synthesis.
- A slight roughness is audible on headphones in some utterances.
- Browser (WASM) and Node channels are deferred to a later release; the runtime keeps compiling for `wasm32-unknown-unknown`.
- An int8 (W8A8) weight variant for weaker devices is planned as a separate weights file.

[0.4.0]: https://github.com/VoxRT/LinnetTTS/releases/tag/v0.4.0
[0.3.0]: https://github.com/VoxRT/LinnetTTS/releases/tag/v0.3.0
[0.2.1]: https://github.com/VoxRT/LinnetTTS/releases/tag/v0.2.1
[0.2.0]: https://github.com/VoxRT/LinnetTTS/releases/tag/v0.2.0
[0.1.1]: https://github.com/VoxRT/LinnetTTS/releases/tag/v0.1.1
[0.1.0]: https://github.com/VoxRT/LinnetTTS/releases/tag/v0.1.0

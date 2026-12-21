# Contributing to LinnetTTS

Thank you for your interest. This page says what the repository can take, how to build and test, and what a pull request needs.

## What this repository is

LinnetTTS is the on-device side of VoxRT's text-to-speech: the Rust runtime and kernels, the C API, the Android, iOS, Linux and
Python bindings, the PyTorch reference package, the tools that convert and benchmark, and the documentation. The model weights
are released separately by VoxRT as `weights-vN` releases; the `linnet-en-35m` releases (`weights-v1`, `weights-v2`) are Apache-2.0, and
each weights release states its license. Training code and the voice encoder are not part of the
repository: the encoder runs in VoxRT Studio, which is where voices are made.

## What we welcome

- Bug fixes anywhere in the repository.
- Runtime and kernel work: speed, memory, portability. Keep the golden vectors passing (below).
- Bindings and platform ports: improvements to the existing Android, iOS, Linux and Python bindings; new platforms as a
  feature request or a discussion first, then a pull request.
- Tools, examples and documentation, including corrections to the model card and benchmarks when you can reproduce them.

## What we cannot take

- The voice encoder or any way to create voice files inside the repository. Voices are made in
  [VoxRT Studio](https://app.voxrt.com/signup?product=linnet); see "Custom voices" in the README.
- Retrained, fine-tuned or converted weights, other languages, and changes to the weights container format
  (`docs/weights-format.md`) that no released weights file needs. Open a discussion if you think the format needs a change.
- Voice files or recordings of real people, including the contributor's own voice: everything in the repository is Apache-2.0
  and redistributable without limit, which does not fit a voice tied to a person's consent. Custom voices from Studio are under
  their own terms and cannot be committed either.
- Changes that alter the audio the released weights produce cannot be merged on their own: the golden vectors are the contract
  between the Rust runtime and the PyTorch package, and they are regenerated only with a weights release (see below).

## Before you start

For anything beyond a small fix, open an issue or a discussion first so the work is not wasted. Say which platform you can test
on; we can usually cover the others.

## Building and testing

- Rust: `cd runtime && cargo test --release` runs the suite including the golden comparison against `tests/goldens/`
  (a missing input skips a golden test; `cargo test -- --nocapture` shows the `SKIPPED` line).
- Text normalizer: `pytest tests/textnorm` (Python reference) and `cargo test -p linnet-tts textnorm` (runtime); before a
  release also the differential test `tools/textnorm_diff.py --fuzz 20000 --seed 1` (see `tests/textnorm/README.md`),
  which must report zero mismatches between the two implementations.
- Python wheel: `cd bindings/python && maturin build --release`, install the wheel, then `pytest bindings/python/tests`.
- PyTorch package: `pip install ./python`, then `pytest tests/test_ref_goldens.py` with `LINNET_WEIGHTS` pointing at the
  `weights-v1` fp32 file and `LINNET_TOKENIZER` at the tokenizer (the `ref` vectors were recorded with the v1 LM; see
  `tests/goldens/ref/README.md`). Without the variables the test is skipped.
- Android, iOS and Linux: see `bindings/README.md`, `bindings/android/README.md`, `bindings/ios/README.md` and
  `bindings/linux/README.dist.md`; `build/` holds the packaging scripts.

Weights and the tokenizer are downloaded from the GitHub release or the Hugging Face mirror as the README describes; they are
not committed.

## Golden vectors

`tests/goldens/hello` and `tests/goldens/meeting` are shared by the Rust runtime and the PyTorch package, and both must agree
on them; `tests/goldens/ref` checks the PyTorch package against the training-side vectors. A pull request must not change these
files. If your change legitimately alters the output (a numerics fix, for example), say so in the description with the
before/after difference; such a pull request waits for the next weights release, when the goldens are regenerated.

## Pull requests

- One topic per pull request, with a description of what changes and why; the template asks for the tests you ran.
- Add a line to `CHANGELOG.md` under "Unreleased" for anything a user can notice (format: Keep a Changelog).
- Public API changes go into the README and the relevant binding README in the same pull request. The Rust crates, the
  wheel, the AAR and the Swift package share one version number (`vX.Y.Z`).
- Match the surrounding style. CI runs `cargo clippy` with warnings denied; it does not run `cargo fmt`, and the tree is not
  rustfmt-clean, so do not reformat files you are not otherwise changing.
- Performance claims need numbers: `tools/bench_cpu_tts.py` on desktop; on Android and iOS the timing output of the sample
  apps (Android intent extras `autospeak` / `repeat`, iOS launch arguments `-autospeak` / `-threads` / `-repeat`) or the iOS
  hosted tests' timing report, with the device named. See `bindings/README.md`.

## Sign-off and license

Contributions are accepted under the repository's license, Apache-2.0, as Section 5 of that license already provides, and we
ask for a Developer Certificate of Origin sign-off on every commit (`git commit -s`, which adds
`Signed-off-by: Your Name <you@example.com>`). The sign-off states that you wrote the change or have the right to submit it
under that license (text at <https://developercertificate.org>).

## Security

Do not report vulnerabilities in public issues; see [SECURITY.md](SECURITY.md).

## Conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

# Model card: `linnet-en-35m`

## Summary

Linnet is a lightweight on-device text-to-speech model: an autoregressive flow language model that emits one continuous 48-dimensional
latent per 80 ms step (two 24-dimensional codec frames at 25 Hz) with a single flow evaluation per step, followed by a Vocos-style neural
codec decoder that turns latents into 24 kHz audio. The model speaks English in a voice given as a voice-prompt latent,
streams audio from the first step, and runs in real time on a single phone- or desktop-class CPU core. It ships with two built-in voices; the encoder that produces
latents from recordings is not part of this release: a voice of your own is made in [VoxRT Studio](https://app.voxrt.com/signup?product=linnet)
("Custom voices" below); for brand voices and other arrangements, [talk to us](https://voxrt.com/try).

| | |
|---|---|
| Parameters | 41.4 M total: flow LM 31.5 M (text table 3.1 M), codec decoder 9.9 M |
| Sample rate | 24 kHz, mono |
| Latent grid | 25 Hz codec frames (24-dim); LM step 12.5 Hz (48-dim) |
| Context | voice prompt (the built-in voices: 6 s → 76 LM positions; training used ≈5 s prompts) + text tokens + generated steps, capped by `max_frames` (default 300 steps = 24 s) |
| Text frontend | SentencePiece unigram, 6000 pieces, no phonemizer. The model itself has no text normalisation; since runtime 0.4.0 the runtime spells out numbers, dates, times, currency, units and symbols as words before tokenization (standalone words and abbreviations such as `Dr.` or `No.` stay as written; letters that belong to a number span, such as units, currency codes and am/pm, are spoken out; `docs/text-normalization.md`; English and German rules; off with `normalize` = false) |
| Sampling | 1 flow step per frame; `temp` scales the Gaussian draw (default 0.3); classifier-free guidance `cfg` on the trunk output: v2 declares 1.0 (guidance is distilled into the model, one trunk pass per step), v1 ran with 2.0; EOS head |
| Weights | safetensors `linnet-tts/1`; fp16 matrices for the runtime, fp32 reference; v2 declares `default_cfg` / `default_eos_threshold` in the metadata (runtime 0.3.0 or later); optional `lang` and `tokenizer_sha256` keys (runtime 0.4.0 or later reads them; absent in v1 and v2, where the language defaults to English) |
| Languages | English only |
| License | Apache-2.0: weights, tokenizer and built-in voices, like the code |

## Architecture

- **Trunk**: 6 pre-LayerNorm transformer layers, width 512, 8 heads, rotary positions (interleaved pairs, max period 10⁴), GELU (tanh) FFN
  with 4× expansion and no biases. Inputs: a learned "begin voice" embedding, the projected voice-prompt latents, the text token embeddings,
  then the projected previously generated latents. KV cache for streaming.
- **Flow head**: 6 AdaLN MLP blocks of width 512 conditioned on the trunk state and on two sinusoidal time embeddings; at inference the head is
  evaluated once per step on `x0 ~ N(0, temp·I)` and the latent is `x0 + v`. Latents are generated in a normalised space and de-normalised with
  stored mean/std.
- **EOS head**: a single logit on the trunk state; the step on which it fires is not emitted.
- **Codec decoder**: 1×1 projection 24→384, 2 causal ConvNeXt blocks at 25 Hz, ×4 upsampling to the 100 Hz STFT-column grid, 8 causal ConvNeXt blocks,
  a linear head producing 513 log-magnitudes and 513 phases per column, inverse FFT (1024) with a 960-sample Hann window, hop 240, causal overlap-add.
  The decoder reproduces its input delayed by 720 samples; the runtime compensates for this.

Every operator is causal; there is no lookahead anywhere in the chain. See `docs/streaming-contract.md` and `docs/weights-format.md`.

## Training data and licenses

All training data comes from public corpora whose licenses permit commercial use. No proprietary or user data was used. Common Voice was used for
validation only. Each corpus was resampled to 24 kHz, filtered for bandwidth and noise, and cut into utterances; the recordings themselves are not
redistributed with this model. The copyright of the recordings remains with their original creators.

**Codec** (encoder + decoder, trained first and then frozen; the decoder is part of this release): 5 612 hours in 8 languages.

| corpus | language | hours | license | source |
|---|---|---|---|---|
| CML-TTS (de, es, fr, it, pt) | de/es/fr/it/pt | 2 302 | CC BY 4.0 | [OpenSLR 146](https://www.openslr.org/146/), LibriVox recordings |
| HiFiTTS-2 | en | 1 220 | CC BY 4.0 (manifests); audio from LibriVox (public domain) | [nvidia/hifitts-2](https://huggingface.co/datasets/nvidia/hifitts-2) |
| Emilia-YODAS (de, fr, zh) | de/fr/zh | 956 | CC BY 4.0 (the base Emilia set, CC BY-NC 4.0, was not used) | [amphion/Emilia-Dataset](https://huggingface.co/datasets/amphion/Emilia-Dataset), derived from YODAS2 (YouTube, CC BY 3.0) |
| LibriTTS-R | en | 507 | CC BY 4.0 | [OpenSLR 141](https://www.openslr.org/141/) |
| HUI-Audio-Corpus-German (clean) | de | 248 | CC0 (as stated by the authors, arXiv 2106.06309); LibriVox recordings | [opendata.iisys.de](https://opendata.iisys.de/dataset/hui-audio-corpus-german/) |
| YO-CPT-ru | ru | 163 | CC BY 4.0 (annotations); audio CC BY 3.0 (YouTube, via YODAS2) | [NCSpeech/YO-CPT-ru](https://huggingface.co/datasets/NCSpeech/YO-CPT-ru) |
| AISHELL-3 | zh | 82 | Apache-2.0 | [OpenSLR 93](https://www.openslr.org/93/) |
| Thorsten-Voice TV-44kHz-Full | de | 39 | CC0 1.0 | [Thorsten-Voice/TV-44kHz-Full](https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full) |
| Crowdsourced Latin American Spanish | es | 36 | CC BY-SA 4.0 | [OpenSLR 61, 71–75](https://www.openslr.org/61/) |
| Vibravox (speech_clean, headset) | fr | 31 | CC BY 4.0 | [Cnam-LMSSC/vibravox](https://huggingface.co/datasets/Cnam-LMSSC/vibravox) |
| SIWIS French Speech Synthesis Database | fr | 11 | CC BY 4.0 | [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/2353) |
| Other public speech data | ru | 17 | commercial use permitted | — |

**Flow LM** (this release): 6 012 hours of English speech with word-level alignments.

| corpus | hours | license | source |
|---|---|---|---|
| Emilia-YODAS (en) | 4 192 | CC BY 4.0 | [amphion/Emilia-Dataset](https://huggingface.co/datasets/amphion/Emilia-Dataset) |
| HiFiTTS-2 | 1 220 | CC BY 4.0; audio from LibriVox (public domain) | [nvidia/hifitts-2](https://huggingface.co/datasets/nvidia/hifitts-2) |
| LibriTTS-R | 527 (LM-side selection; the codec used 507 h of the same corpus) | CC BY 4.0 | [OpenSLR 141](https://www.openslr.org/141/) |
| synthetic speech for numbers, dates, currencies and similar formats | 74 | generated with Qwen3-TTS (Apache-2.0, no restrictions on outputs), in the voices of corpus speakers | [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) |

About 10 % of the LM utterances also carried an alternative written form of the transcript (digits instead of words), generated with a text model.

Notes on specific licenses:

- *CC BY-SA 4.0* (Latin American Spanish, 0.6 % of the codec data): whether trained weights are an "adaptation" under ShareAlike is legally unsettled.
  The set is credited here with its license; the weights are published under Apache-2.0.
- *YouTube-derived corpora* (Emilia-YODAS, YO-CPT-ru): the CC BY licenses were declared by the video authors and collected by the corpus authors,
  who honour removal requests.

Training-time tools that are not part of the release: a WavLM model (MIT) served as a feature teacher for the codec encoder; the decoder follows the
Vocos architecture (Vocos: Siuzdak, 2023) in our own implementation; the LM was trained with a training library whose code is not included here.
Please cite the Emilia papers (arXiv 2407.05361, 2501.15907) when citing the data.

## Evaluation

- Listening (v2 vs v1): in blind pairwise listening on the same texts, voices and seeds, v2 was judged equal to or cleaner than v1 in most pairs
  and rougher in a minority; the remaining roughness is a known limitation (below). v2 follows the texts more closely than v1 on the same test
  sentences (we do not publish word error rates: they depend on the recogniser and the text normalisation more than on the model).
- Listening (v1, October 2026): in blind comparisons against the codec's own reconstruction of real speech, listeners ranked the model's output slightly
  rougher than the reconstruction in roughly half of the pairs; against real speech, the codec reconstruction itself is distinguishable.
- fp16 vs fp32 weights: no audible difference in blind listening, for v1 and again for v2 (every blind pair of the v2 check was judged equal); the two produce different but equally valid samples because the one-step flow
  amplifies tiny numerical differences into a different trajectory.
- Numerical parity: the PyTorch package reproduces the training-side implementation bit for bit on the reference vectors in `tests/goldens/ref`
  (recorded with the v1 LM; the decoder vectors apply to v2 as well);
  with the fp32 weights the Rust runtime matches the PyTorch package within 1e-4 on latents (measured ≤ 5e-5) and within 1e-2 on audio
  (SNR ≥ 70 dB on the goldens; the decoder amplifies latent-level differences). The fp16 export is not held to these tolerances: it
  drifts further, as described above.

## Performance (Rust runtime, fp16 weights)

Measured with `weights-v1` (two trunk passes per step). `weights-v2` does one pass per step; on the desktop CPU below this changes the step
time by less than 10 % (the step is bound by weight reads, not arithmetic), single-core phone numbers for v2 will be added when measured.

One step produces 80 ms of audio (one LM step plus two decoder frames). Output is bit-identical for any thread count on a given
platform; across CPU architectures and C libraries the samples differ below 2e-3 absolute (SNR above 60 dB). Real-time
factor = mean step time / 80 ms; "first audio" is the prime pass plus the first step, measured in a command-line or test harness
unless stated, with the voice part of the prefix recomputed in every prime pass (the 0.1.x runtime). Since runtime 0.2.0 a
prepared voice leaves only the text rows in the prime pass: on one Core i9 core a 44-character sentence primes in 14 ms instead of 67 ms
and the first audio follows at 22 ms instead of 75 ms; the phone and Mac figures with a prepared voice are in the
repository README ("Performance") and in `bindings/README.md` ("Prepared voices").

| device | threads | per step | first audio after text | real-time factor |
|---|---|---|---|---|
| desktop x86-64, Core i9-13900K (AVX2) | 1 | 7.0–7.4 ms | 75–103 ms | 9 % |
| desktop x86-64, Core i9-13900K (AVX2, auto) | 4 | 2.5 ms | 25 ms | 3 % |
| Snapdragon 662, Cortex-A73 (Android) | 1 | 42.4 ms | — | 53 % |
| Snapdragon 662, 4 big cores (Android, auto) | 4 | 14.3 ms | ≈250 ms (sample app) | 18 % |
| Raspberry Pi Zero 2 W, Cortex-A53 1 GHz (Linux) | 1 | 158 ms | — | 198 % |
| Raspberry Pi Zero 2 W, 4 cores (Linux, auto) | 4 | 59–60 ms | — | 75 % |
| iPhone 11, A13 (iOS) | 1 (auto) | 6.7–7.1 ms | 107–116 ms | 8–9 % |
| iPhone 13 Pro Max, A15 (iOS) | 1 (auto) | 5.5 ms | 85 ms | 7 % |
| iPhone 13 Pro Max, A15 (iOS) | 2 | 4.6 ms | 51 ms | 6 % |
| Apple M5 (macOS) | 1 | 3.3 ms | — | 4 % |

Measured without real-time pacing; when synthesis is paced to playback, mobile power management raises the step time 3–4× (see
`bindings/README.md`, "Playback and step time"). An integer (W8A8) variant for weaker devices and a browser build are planned for a later release.

Against other small CPU models on the same desktop (one thread, Python packages, same texts): pocket-tts 100 M runs at
24 % real time on two cores, Kokoro-82M at 52 %, Piper medium at 6 %, Linnet at 11 % (step time plus prime and the Python
loop) with the smallest resident memory of the streaming models. Method and full table: `docs/benchmarks.md` in the repository.

## Built-in voices

Both built-in voices are synthetic: they were designed from a text description with Qwen3-TTS-12Hz-1.7B-VoiceDesign (Apache-2.0),
not cloned from a recording of a particular speaker. A 6 s utterance of each designed voice was resampled to 24 kHz,
peak-normalised to −3 dBFS and encoded into the voice latent that ships here; no denoising was applied.

| voice | file | description used for the design |
|---|---|---|
| `linnet-en-f1` | `voices/linnet-en-f1.npy` (76 × 48) | a bright, confident female voice in her late twenties, American accent, natural energy, news-presenter clarity |
| `linnet-en-m1` | `voices/linnet-en-m1.npy` (76 × 48) | a deep, intense male voice with an American accent, documentary narrator, calm and authoritative |

The voices are licensed under Apache-2.0 with the rest of the release and may be used as product voices. Because they are
synthetic, no voice-performer credit applies.

## Custom voices

A voice of your own is made in [VoxRT Studio](https://app.voxrt.com/signup?product=linnet), VoxRT's web service: the voice encoder that
turns a recording into the voice-prompt latent is not published and runs on our side, while synthesis stays on-device. Upload
10 seconds to 2 minutes of one speaker in any English accent (a quiet room, any common format) and pick the 3–10 seconds that become
the voice (5–8 seconds of clean speech works best), or describe a voice by accent, age and tone. The voice is usually ready within a
couple of minutes and reads ten test phrases before you pay (a one-time price per voice, shown in Studio; no per-character, per-user or per-device fees).
You receive a voice file in the same `[T, 48]` format as the built-in voices, loaded with `load_voice` / `loadVoice` in every binding,
plus the recording segment it was made from; the voice may ship in your products, commercial ones included, under the
[custom voice terms](https://app.voxrt.com/terms#custom-voices). Clone only your own voice or one you have the speaker's written consent to clone; described
voices must not imitate a real, identifiable person. Brand voices, other languages and wider licensing: [talk to us](https://voxrt.com/try).
More at [voxrt.com/text-to-speech](https://voxrt.com/text-to-speech).

## Intended use and limitations

- English only; other languages produce garbage.
- Numbers, dates, currencies, phone numbers, version strings: the model reads written-out words reliably, raw digit formats only sometimes
  (for example "1359" or "$19.99" are often misread). The runtime spells out numbers, dates, times, currency, units and symbols as words
  before tokenization (standalone words and abbreviations such as `Dr.` or `No.` stay as written; letters that belong to a number span,
  such as units, currency codes and am/pm, are spoken out; runtime 0.4.0 or later;
  `docs/text-normalization.md`); the model itself was trained mostly on written-form text, so passing digits with normalization off
  reproduces the earlier behaviour. Long runs of digits spoken as digits (with
  normalization off) can keep v2 from stopping until `max_frames`; set `max_frames` to the length you expect.
- Voice latents: the model is conditioned on a latent of about 5–6 s of clean speech from one speaker, peak-normalised to −3 dBFS (the
  built-in voices: 6 s); short or
  spontaneous prompts drift in timbre, and room acoustics or noise degrade the voice.
- Audio quality: a slight roughness is audible on headphones in some utterances; not audible on laptop speakers.
- Responsible use (a request, not a license condition): please do not use the model to impersonate a real person or to present its
  output as a genuine recording, and use a voice made from someone's recording only with their consent.
- Not designed or certified as the sole means of conveying safety-critical or emergency information. The release is provided as is,
  without warranties (Apache-2.0, Sections 7 and 8).

## Versioning

`linnet-en-35m` v2 (`weights-v2`, December 2026): the flow LM is distilled from a 24-layer teacher of the same width, trained on the same data;
classifier-free guidance is folded into the model (`default_cfg` 1.0 and `default_eos_threshold` -1.0 in the metadata, LM step 200 000, EMA),
so the runtime does one trunk pass per step. The codec decoder, the tokenizer and the two built-in voices are the v1 files. Requires LinnetTTS 0.3.0 or later.

`linnet-en-35m` v1 (`weights-v1`, October 2026): LM step 800 000, EMA; runs with `cfg` 2.0 (two trunk passes per step) on every runtime version.
The weights file records the training step and whether EMA weights are stored in its metadata.

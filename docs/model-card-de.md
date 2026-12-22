# Model card: `linnet-de-35m`

Draft for the first German weights release (`weights-de-v1`). Lines marked **[to be completed before release]** are
filled in by the maintainers from the release checks; nothing in them is final.

## Summary

Linnet is a lightweight on-device text-to-speech model: an autoregressive flow language model that emits one continuous 48-dimensional
latent per 80 ms step (two 24-dimensional codec frames at 25 Hz) with a single flow evaluation per step, followed by a Vocos-style neural
codec decoder that turns latents into 24 kHz audio. `linnet-de-35m` is the German model of the family: the same architecture, size and
codec as `linnet-en-35m`, with a flow LM and a tokenizer trained on German text. It speaks German in a voice given as a voice-prompt
latent, streams audio from the first step, and runs in real time on a single phone- or desktop-class CPU core. The encoder that produces
voice latents from recordings is not part of this release: a voice of your own is made in [VoxRT Studio](https://app.voxrt.com/signup?product=linnet)
("Custom voices" below); for brand voices and other arrangements, [talk to us](https://voxrt.com/try).

| | |
|---|---|
| Parameters | 41.4 M total: flow LM 31.5 M (text table 3.1 M), codec decoder 9.9 M (the same figures as `linnet-en-35m`) |
| Sample rate | 24 kHz, mono |
| Latent grid | 25 Hz codec frames (24-dim); LM step 12.5 Hz (48-dim) |
| Context | voice prompt + text tokens + the steps produced so far, capped by `max_frames` (default 300 steps = 24 s) |
| Text frontend | SentencePiece unigram, 6000 pieces, trained on German text (a different model from the English tokenizer; the weights archive carries its own `tokenizer.model`, and the weight file records its hash as `tokenizer_sha256`), no phonemizer. The model itself has no text normalisation; runtime 0.4.0 or later reads `lang: de` from the weight file and spells out numbers, dates, times, currency, units and symbols as German words before tokenization (`docs/text-normalization.md`; off with `normalize` = false) |
| Sampling | 1 flow step per frame; `temp` scales the Gaussian draw (default 0.3); classifier-free guidance is distilled into the model, so the file declares `default_cfg` 1.0 (one trunk pass per step) and `default_eos_threshold` -1.0; EOS head |
| Weights | safetensors `linnet-tts/1`; fp16 matrices for the runtime, fp32 reference; metadata keys `default_cfg`, `default_eos_threshold`, `lang: de`, `tokenizer_sha256` (runtime 0.4.0 or later reads all four; 0.3.0 reads the first two and treats the text as English) |
| Languages | German only |
| License | Apache-2.0: weights, tokenizer and built-in voices, like the code |

## Architecture

The architecture is that of `linnet-en-35m`; see its model card (`docs/model-card.md`, "Architecture") and `docs/weights-format.md`.
In short: a 6-layer pre-LayerNorm transformer trunk of width 512 with rotary positions and a KV cache, a 6-block AdaLN flow head evaluated
once per step, a single-logit EOS head, and a causal Vocos-style codec decoder (24 → 384 channels, ConvNeXt blocks at 25 Hz and 100 Hz,
513 log-magnitudes and 513 phases per column, inverse FFT with a 960-sample window and hop 240, 720 samples of output delay that the
runtime compensates for). Every operator is causal; there is no lookahead anywhere in the chain.

The codec decoder in this release is the decoder of `linnet-en-35m` (`weights-v1` and `weights-v2`), tensor for tensor: the codec is
shared across the languages of the family, and only the flow LM and the tokenizer are German.

## Training data and licenses

All training data comes from public corpora whose licenses permit commercial use. No proprietary or user data was used. Each corpus was
resampled to 24 kHz, filtered for bandwidth and noise, and cut into utterances; the recordings themselves are not redistributed with
this model. The copyright of the recordings remains with their original creators.

**Codec** (encoder + decoder, trained first and then frozen; the decoder is part of this release): the codec of `linnet-en-35m`, trained
on 5 612 hours in 8 languages, German among them. The corpus table and the notes on specific licenses are in the model card of
`linnet-en-35m` (`docs/model-card.md`, "Training data and licenses") and apply to this release unchanged.

**Flow LM** (this release): German speech with word-level alignments, from public corpora.

**[to be completed before release]** corpus table in the format of the `linnet-en-35m` card (corpus, hours, license, source), the total
number of hours, the share of utterances that also carried an alternative written form of the transcript (digits instead of words),
and the notes on specific licenses.

Training-time tools that are not part of the release: a WavLM model (MIT) served as a feature teacher for the codec encoder; the decoder
follows the Vocos architecture (Vocos: Siuzdak, 2023) in our own implementation; the LM was trained with a training library whose code
is not included here. The flow LM was distilled from a 24-layer teacher of the same width, trained on the same data.

## Evaluation

**[to be completed before release]** from the release listening check: blind pairwise listening of the distilled model against its
teacher on the same texts, voices and seeds (judged on roughness, metallic artefacts and noise), and the fp16-versus-fp32 listening check.
No word error rates are published: they depend on the recogniser and the text normalisation more than on the model.

- Numerical parity: with the fp32 weights the Rust runtime matches the PyTorch package as for `linnet-en-35m` (the two models share the
  code paths and the decoder). The fp16 export is not held to those tolerances: it drifts further, and the two produce different but
  equally valid samples because the one-step flow amplifies tiny numerical differences into a different trajectory.

## Performance (Rust runtime, fp16 weights)

The model has the same architecture, size and sampling defaults as `linnet-en-35m` `weights-v2`, so the step time and memory of that
model apply (its model card, "Performance", and the repository README): one step produces 80 ms of audio, one trunk pass per step. The
figures are measured on English text; the step time does not depend on the language, only the number of steps per sentence does.

**[to be completed before release]** step time and first-audio latency of this model measured on at least one desktop and one phone.

## Built-in voices

**[to be completed before release]** built-in voices: see the release notes of `weights-de-v1`. The voice files are `[T, 48]` float32
voice-prompt latents, loaded with `load_voice` / `loadVoice` in every binding, exactly like the voices of `linnet-en-35m`; the voice
prompt carries the speaker, not the language, so voices made for one Linnet model work with the other.

## Custom voices

A voice of your own is made in [VoxRT Studio](https://app.voxrt.com/signup?product=linnet), VoxRT's web service: the voice encoder that
turns a recording into the voice-prompt latent is not published and runs on our side, while synthesis stays on-device. Upload
10 seconds to 2 minutes of one speaker (a quiet room, any common format) and pick the 3–10 seconds that become the voice
(5–8 seconds of clean speech works best). You receive a voice file in the same `[T, 48]` format as the built-in voices, plus the
recording segment it was made from; the voice may ship in your products, commercial ones included, under the
[custom voice terms](https://app.voxrt.com/terms#custom-voices). Clone only your own voice or one you have the speaker's written consent
to clone. Brand voices, other languages and wider licensing: [talk to us](https://voxrt.com/try). More at
[voxrt.com/text-to-speech](https://voxrt.com/text-to-speech).

## Intended use and limitations

- German only; other languages produce garbage.
- Numbers, dates, currencies, phone numbers, version strings: runtime 0.4.0 or later spells them out as German words before
  tokenization (`docs/text-normalization.md`); grammatical case and gender of a spelled-out number follow the rules' reading of the
  left context and can be wrong in some sentences. With normalization off the model receives the text as written; set `max_frames` to
  the length you expect.
- Voice latents: the model is conditioned on a latent of about 5–6 s of clean speech from one speaker, peak-normalised to −3 dBFS;
  short or spontaneous prompts drift in timbre, and room acoustics or noise degrade the voice.
- Audio quality: a slight roughness is audible on headphones in some utterances; not audible on laptop speakers.
- Long strings of digits may run to `max_frames` instead of stopping at the end of the text; the normalizer makes this rare.
- Responsible use (a request, not a license condition): please do not use the model to impersonate a real person or to present its
  output as a genuine recording, and use a voice made from someone's recording only with their consent.
- Not designed or certified as the sole means of conveying safety-critical or emergency information. The release is provided as is,
  without warranties (Apache-2.0, Sections 7 and 8).

## Versioning

`linnet-de-35m` v1 (`weights-de-v1`, **[release date to be completed]**): the first German model. The flow LM is distilled from a 24-layer
teacher of the same width trained on the same data; classifier-free guidance is folded into the model (`default_cfg` 1.0 and
`default_eos_threshold` -1.0 in the metadata, LM step 200 000, EMA), so the runtime does one trunk pass per step. The codec decoder is the
decoder of `linnet-en-35m`; the tokenizer is German and ships in the archive; the file declares `lang: de` and the tokenizer's
`tokenizer_sha256`. Requires LinnetTTS 0.4.0 or later for the German text normalizer (0.3.0 loads the file and applies the sampling
defaults, but normalizes nothing and knows no language).

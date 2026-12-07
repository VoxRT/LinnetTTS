# License of the test fixtures

The files under `tests/goldens/` are licensed under the Apache License 2.0, like the rest of the repository (`LICENSE` at
the repository root).

- `ref/voice_f1_latent.bin` and `ref/voice_m1_latent.bin` are copies of the built-in voices `linnet-en-f1` and
  `linnet-en-m1` from the `weights-v1` release (the same files ship in `weights-v2`).
- `ref/voice_f1_prompt.bin` and `ref/voice_m1_prompt.bin` are the synthetic designed-voice utterances the two voices were
  encoded from (generated with Qwen3-TTS VoiceDesign), and `ref/voice_f1_roundtrip.bin` and `ref/voice_m1_roundtrip.bin`
  their codec reconstructions. No recording of a real person is included.
- The remaining files (`ref/*_latents.bin`, `ref/*_noise.bin`, `ref/*_wav.bin`, `ref/dec_*.bin`, `hello/*`, `meeting/*`)
  are model inputs and outputs recorded for the golden tests.

# LinnetTTS @VERSION@ — C library for Linux (@ARCH@)

Lightweight on-device text-to-speech: a flow language model over a 25 Hz continuous-latent codec with a
Vocos-style decoder, ~41M parameters, streaming synthesis at 24 kHz. Built from the Rust runtime for
`@TARGET@`; the library has no dependencies beyond libc, libm, libpthread, libdl and libgcc_s; the x86_64 build picks
AVX2+FMA kernels at run time, the aarch64 build uses NEON.

```
lib/liblinnet_tts.so    shared library
lib/liblinnet_tts.a     static library
include/linnet_tts.h    C header (the whole API)
examples/               synth.c (offline), stream.c (streaming), Makefile
```

## Use

```c
#include <stdlib.h>
#include "linnet_tts.h"

linnet_model *model; linnet_voice *voice;
linnet_model_load("linnet-en-35m.fp16.safetensors", "tokenizer.model", &model);
linnet_voice_load("voice.npy", &voice);
linnet_voice_prepare(model, voice);   /* once per voice: sessions then skip the voice part of the prime pass */

size_t cap = 300 * linnet_samples_per_step(model), n;
float *pcm = malloc(cap * sizeof(float));
linnet_synthesize(model, voice, "Hello there.", NULL, pcm, cap, &n);   /* n samples at 24 kHz */

linnet_voice_free(voice);
linnet_model_free(model);
```

Streaming: `linnet_session_new` → `linnet_session_prime(text)` → `linnet_session_step` until it writes 0
samples; a prepared voice makes the prime pass cost only the text rows, and a re-primed session keeps the voice too. Each step is 80 ms of audio (1920 samples); the first chunk is 720 samples shorter and the last is
720 zeros (an utterance that ends on its first step yields no chunk), so the chunks concatenate to exactly what
`linnet_synthesize` returns. Every fallible function returns `LINNET_OK` (0) or a negative `LINNET_ERR_*` code;
`linnet_last_error()` has the message.

Parameters (`linnet_params`, pass NULL for defaults): `temp` 0.3, `cfg` and `eos_threshold` from the weight file
(`linnet_default_params()` returns them; 2.0 / -1.0 for the v1 weights; NAN in the struct also means "the weights' value"),
`max_frames` 300 (24 s), `seed` 0, `normalize` 1, `allow_digits_passthrough` 0. Fill a struct of your own with
`linnet_default_params()` first and then change what you need, so that fields added in later versions carry their
defaults. The same seed and parameters always give the same audio.

Text normalization: `linnet_session_prime` and `linnet_synthesize` run the text through a rule-based normalizer for the
model's language before tokenizing it (numbers, dates, times, money, units and the like are spelled out) unless
`normalize` is 0. The language comes from the weight file (`lang` in its metadata; `en` for the v1 and v2 weights):
`linnet_model_language(model)` returns the tag, `linnet_model_set_language(model, "de")` switches the rules (a BCP-47
tag; `LINNET_ERR_INVALID_ARG` for a language without rules, nothing changes). `linnet_normalize_text(model, text,
params, out, cap, &written)` writes what the model will say (`out = NULL, cap = 0` queries the size; `synth.c` prints
it); `allow_digits_passthrough` 1 leaves digit runs no rule covered as digits instead of reading them one by one (a safety
valve: the shipped rules cover every digit run, so today it changes nothing).
`linnet_textnorm_version()` is the normalizer's contract version. Details: `docs/text-normalization.md` in the
repository.

## Link

```sh
cc -O2 -Iinclude examples/synth.c -Llib -llinnet_tts -Wl,-rpath,'$ORIGIN/lib' -lm -o synth      # shared
cc -O2 -Iinclude examples/synth.c lib/liblinnet_tts.a -lpthread -ldl -lm -o synth              # static
cc -O2 -Iinclude examples/stream.c -Llib -llinnet_tts -Wl,-rpath,'$ORIGIN/lib' -lm -o stream    # streaming example
```

A program built against a 0.3.x header is not binary-compatible with this library (`linnet_params` grew): rebuild it
against the 0.4.0 header, and always fill the struct with `linnet_default_params()` first.

Model weights are distributed separately (https://github.com/VoxRT/LinnetTTS, "Weights"); weight files that declare
their sampling defaults in the metadata need runtime 0.3.0 or later; text normalization needs 0.4.0 or later.
The code in this archive is Apache-2.0 (see LICENSE), as are the weights, tokenizer and built-in voices of the
`weights-v1` and `weights-v2` releases; future weights releases state their own license.

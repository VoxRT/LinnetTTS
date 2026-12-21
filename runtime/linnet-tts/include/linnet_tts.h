/* LinnetTTS C API. See runtime/linnet-tts/src/c_api.rs for the contract.
 *
 * Every fallible function returns a status (LINNET_OK = 0, negative on error).
 * Handles come from *_load / *_new and go back through *_free; the
 * library never returns memory the caller has to free. A session keeps a
 * pointer to its model: free sessions before the model. A session handle is
 * single-threaded; a model may serve many sessions on different threads, and
 * a voice may be prepared and used for session creation from any threads
 * (linnet_voice_prepare replaces its state under a lock).
 */
#ifndef LINNET_TTS_H
#define LINNET_TTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINNET_OK 0
#define LINNET_ERR_INVALID_ARG (-1)
#define LINNET_ERR_IO (-2)
#define LINNET_ERR_FORMAT (-3)
#define LINNET_ERR_SHAPE (-4)
#define LINNET_ERR_BUFFER_TOO_SMALL (-5)
#define LINNET_ERR_INTERNAL (-6)

typedef struct linnet_model linnet_model;
typedef struct linnet_voice linnet_voice;
typedef struct linnet_session linnet_session;

/* Sampling parameters. Pass NULL for the defaults: temp 0.3, max_frames 300,
 * seed 0, normalize 1, allow_digits_passthrough 0, and the cfg / eos_threshold
 * the weight file declares (2.0 / -1.0 for the v1 weights, 1.0 / -1.0 for
 * weights with guidance baked in). Fill a struct of your own with
 * linnet_default_params() first and then change what you need, so that fields
 * added in later versions carry their defaults. NAN in cfg or eos_threshold
 * also means "the model's default"; linnet_default_params() gives the resolved
 * values. Any other non-finite value (inf) is rejected when the session is
 * created. */
typedef struct linnet_params {
  float temp;          /* variance of the flow start noise; 0 = deterministic */
  float cfg;           /* classifier-free guidance weight; 1 = off (one trunk pass); NAN = model default */
  float eos_threshold; /* stop when the end-of-speech logit exceeds this; NAN = model default */
  uint32_t max_frames; /* upper bound on LM steps (80 ms each), at least 1 */
  uint64_t seed;       /* noise generator seed */
  int normalize;       /* non-zero: run the text normalizer before tokenizing (numbers, dates,
                          money, units spelled out in the model's language); 0: tokenize the
                          text as given. Default 1. */
  int allow_digits_passthrough; /* with normalize: non-zero leaves digit runs the rules did not
                          cover as digits; 0 reads them digit by digit, so the tokenized text
                          never contains 0-9. Default 0. */
} linnet_params;

/* Defaults of a loaded model (see linnet_params). */
void linnet_default_params(const linnet_model *model, linnet_params *out);
/* Static version string; do not free. */
const char *linnet_version(void);
/* Version of the text normalizer's contract (the golden vectors it reproduces;
 * "1" today). Static; do not free. */
const char *linnet_textnorm_version(void);
/* Message of the most recent error on the calling thread; do not free. */
const char *linnet_last_error(void);

/* Model: safetensors weights + SentencePiece .model tokenizer. */
int linnet_model_load(const char *weights_path, const char *tokenizer_path, linnet_model **out_model);
void linnet_model_free(linnet_model *model);
uint32_t linnet_sample_rate(const linnet_model *model);
/* Largest chunk linnet_session_step can write (samples per LM step; 1920 for linnet-en-35m). */
size_t linnet_samples_per_step(const linnet_model *model);
/* Threads the model uses: 1 = single-threaded, 0 = automatic (the fast cores,
 * at most 4 on Linux/Android, 1 on iOS/macOS); explicit values are capped at 32.
 * The default is automatic. The audio is identical for every value; the
 * setting applies to existing and future sessions. */
int linnet_set_threads(linnet_model *model, int threads);
int linnet_threads(const linnet_model *model);

/* Text normalization. Every text entry point (linnet_session_prime,
 * linnet_synthesize) runs the text through a rule-based normalizer for the
 * model's language before tokenizing, unless the params say normalize = 0.
 * The language comes from the weight file ("lang" in its metadata; "en" when
 * absent, as in the v1 and v2 releases) and can be overridden per model.
 * linnet_model_language returns the current tag; the string belongs to the
 * model and is valid until the next linnet_model_set_language on it or
 * linnet_model_free (do not free; NULL on a NULL handle).
 * linnet_model_set_language takes a BCP-47 tag ("en", "de-AT": the primary
 * subtag picks the rules) and applies to every session of the model at its next
 * prime; an unknown language is LINNET_ERR_INVALID_ARG (linnet_last_error lists
 * the known ones) and changes nothing, so synthesis itself never fails on the
 * language. A weight file that declares a language this library has no rules
 * for is loaded as usual and its text is tokenized as given.
 * linnet_normalize_text writes the text that would be tokenized for `text`
 * under `params` (NULL = defaults) NUL-terminated into out (cap bytes).
 * *out_written receives the size including the NUL on LINNET_OK and on
 * LINNET_ERR_BUFFER_TOO_SMALL (not on an argument error); when the size
 * exceeds cap the status is LINNET_ERR_BUFFER_TOO_SMALL and nothing is
 * written, so out = NULL, cap = 0 queries the size. Pure and cheap (tens of
 * microseconds for a sentence). To say exactly a text of your own, pass it
 * with normalize = 0. */
const char *linnet_model_language(const linnet_model *model);
int linnet_model_set_language(linnet_model *model, const char *lang);
int linnet_normalize_text(const linnet_model *model, const char *text, const linnet_params *params, char *out,
                          size_t cap, size_t *out_written);

/* Voice: [T, 48] float32 latents, .npy file or in-memory buffer. The width is
 * validated against the model by linnet_voice_prepare, linnet_session_new and
 * linnet_synthesize (LINNET_ERR_INVALID_ARG), not here. */
int linnet_voice_load(const char *path, linnet_voice **out_voice);
int linnet_voice_from_latents(const float *latents, size_t frames, size_t dim, linnet_voice **out_voice);
void linnet_voice_free(linnet_voice *voice);
/* Run the voice through the model once and keep the result in the voice, so
 * that sessions created from it for that model (linnet_session_new,
 * linnet_synthesize) skip the voice part of the prime pass: the first chunk
 * then costs the text rows plus one step instead of the whole prefix (one
 * desktop core: 14 ms instead of 67 ms for a short sentence). The audio is
 * identical. About one prime pass to compute, 2 MB per voice, in memory only.
 * Tied to the model it was prepared for; another model uses the voice
 * unprepared. Preparing again replaces the state. Safe against concurrent
 * session creation from the same voice. */
int linnet_voice_prepare(const linnet_model *model, linnet_voice *voice);
/* 1 when linnet_voice_prepare ran for this model, else 0. */
int linnet_voice_is_prepared(const linnet_model *model, const linnet_voice *voice);

/* Session: streaming synthesis. */
int linnet_session_new(const linnet_model *model, const linnet_voice *voice, const linnet_params *params,
                       linnet_session **out_session);
void linnet_session_free(linnet_session *session);
/* Normalize text (UTF-8) per the session's params (see linnet_normalize_text),
 * tokenize it and run the prefix; may be called again for a new text, and then
 * only the text rows run: the session keeps the voice part of the prefix from
 * its first prime (or from a prepared voice).
 * Text that produces no tokens (empty or whitespace) is LINNET_ERR_INVALID_ARG. */
int linnet_session_prime(linnet_session *session, const char *text);
/* Next chunk of 24 kHz float32 audio; cap must be >= linnet_samples_per_step
 * (checked before the step runs). *out_written == 0 means finished, or not
 * primed yet. The first chunk is samples_per_step - output delay long (1200
 * for linnet-en-35m), later ones samples_per_step, the final one the output
 * delay (720) zeros; an utterance that ends on its first step yields no chunk
 * at all (see docs/streaming-contract.md). */
int linnet_session_step(linnet_session *session, float *out_pcm, size_t cap, size_t *out_written);

/* Whole utterance in one call. *out_written always receives the full length;
 * if it exceeds cap the status is LINNET_ERR_BUFFER_TOO_SMALL and nothing is
 * written, so out_pcm = NULL, cap = 0 queries the size. */
int linnet_synthesize(const linnet_model *model, const linnet_voice *voice, const char *text,
                      const linnet_params *params, float *out_pcm, size_t cap, size_t *out_written);

#ifdef __cplusplus
}
#endif

#endif /* LINNET_TTS_H */

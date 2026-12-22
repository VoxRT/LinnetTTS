/* Offline synthesis: load model + voice, synthesize one sentence, write a 16-bit WAV.
 *
 *   ./synth <weights.safetensors> <tokenizer.model> <voice.npy> "text" out.wav [seed] [--raw]
 *
 * The text goes through the runtime's normalizer (numbers, dates and the like become words);
 * the spoken form is printed. `--raw` turns the normalizer off and says the text as given.
 */
#define _POSIX_C_SOURCE 199309L /* clock_gettime */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "linnet_tts.h"
#include "wav.h"

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int fail(const char *what, int rc) {
  fprintf(stderr, "%s failed (%d): %s\n", what, rc, linnet_last_error());
  return 1;
}

int main(int argc, char **argv) {
  if (argc < 6) {
    fprintf(stderr, "usage: synth <weights> <tokenizer.model> <voice.npy> \"text\" out.wav [seed] [--raw]\n");
    return 2;
  }
  int raw = 0;
  if (argc > 6 && strcmp(argv[argc - 1], "--raw") == 0) {
    raw = 1;
    argc--;
  }
  linnet_model *model = NULL;
  linnet_voice *voice = NULL;
  int rc;

  double t0 = now_ms();
  if ((rc = linnet_model_load(argv[1], argv[2], &model)) != LINNET_OK) return fail("model load", rc);
  if ((rc = linnet_voice_load(argv[3], &voice)) != LINNET_OK) return fail("voice load", rc);
  double load_ms = now_ms() - t0;

  linnet_params params;
  linnet_default_params(model, &params); /* temp 0.3, max_frames 300, seed 0, normalize 1; cfg and eos_threshold from the weights */
  if (argc > 6) params.seed = strtoull(argv[6], NULL, 10);
  params.normalize = !raw;

  printf("language: %s\n", linnet_model_language(model));

  /* What the model will say: the normalizer's output (the text itself with normalize = 0). */
  size_t spoken_len = 0;
  rc = linnet_normalize_text(model, argv[4], &params, NULL, 0, &spoken_len); /* size query */
  if (rc != LINNET_ERR_BUFFER_TOO_SMALL && rc != LINNET_OK) return fail("normalize (size)", rc);
  char *spoken = malloc(spoken_len);
  if (!spoken) { perror("malloc"); return 1; }
  if ((rc = linnet_normalize_text(model, argv[4], &params, spoken, spoken_len, &spoken_len)) != LINNET_OK)
    return fail("normalize", rc);
  if (strcmp(spoken, argv[4]) != 0) printf("spoken as: %s\n", spoken);
  free(spoken);

  uint32_t rate = linnet_sample_rate(model);
  size_t per_step = linnet_samples_per_step(model);
  size_t cap = params.max_frames * per_step;
  float *pcm = malloc(cap * sizeof(float));
  if (!pcm) { perror("malloc"); return 1; }
  size_t n = 0;

  double t1 = now_ms();
  rc = linnet_synthesize(model, voice, argv[4], &params, pcm, cap, &n);
  double synth_ms = now_ms() - t1;
  if (rc != LINNET_OK) return fail("synthesize", rc);

  FILE *f = wav_open(argv[5], rate, (uint32_t)n);
  if (!f) { perror(argv[5]); return 1; }
  wav_write(f, pcm, n);
  wav_close(f, (uint32_t)n);

  double secs = (double)n / rate;
  printf("linnet-tts %s: load %.0f ms, %zu steps, %.3f s audio in %.0f ms (RTF %.1f %%) -> %s\n",
         linnet_version(), load_ms, n / per_step, secs, synth_ms, 100.0 * synth_ms / 1e3 / secs, argv[5]);

  free(pcm);
  linnet_voice_free(voice);
  linnet_model_free(model);
  return 0;
}

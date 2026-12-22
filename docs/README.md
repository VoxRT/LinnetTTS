# LinnetTTS docs

- `model-card.md` — `linnet-en-35m` (English): architecture, training data summary, evaluation, limitations.
- `model-card-de.md` — `linnet-de-35m` (German): the same card for the German weights.
- `weights-format.md` — the safetensors weight container `linnet-tts/1`.
- `streaming-contract.md` — frame-by-frame synthesis contract shared by Python and Rust.
- `text-normalization.md` — what the text normalizer spells out per language, its parameters, and how to add a language.
- `benchmarks.md` — CPU speed, latency and memory against pocket-tts, Kokoro and Piper, with the reproduction script.

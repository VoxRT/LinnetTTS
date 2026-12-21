# Text normalizer golden vectors

`en.jsonl` and `de.jsonl` are the hand-written golden vectors of the LinnetTTS text normalizer.
They are the single source of truth for **both** implementations: the Python reference
(`python/linnet_tts_torch/textnorm/`) and the Rust runtime (`runtime/linnet-tts/src/textnorm/`)
must produce the `expected` string **byte for byte** for every `input`.

## Format

One JSON object per line, UTF-8:

```json
{"id": "en-money-01", "class": "MONEY", "input": "The coffee costs $3.50.", "expected": "The coffee costs three dollars and fifty cents."}
```

* `id` — `<lang>-<class>-<nn>`: language code, class in lower case, two-digit running number
  within the class (file order).
* `class` — the class under test, upper case. Besides the normalizer classes (CARDINAL, ORDINAL,
  DECIMAL, PERCENT, MONEY, MEASURE, DATE, TIME, YEAR, TELEPHONE, DIGITS, VERSION, IDENTIFIER,
  RANGE, SYMBOL, ELECTRONIC) the files use GATE (end-to-end sentences), IDEMPOTENCE (already
  normalized text that must not change), SILENT (markup, emoji, foreign scripts, Unicode
  clean-up), PUNCTUATION, COMPOUND, SENTENCE_END, ENUMERATOR and ABBREV. A vector labelled with
  a class may be a **negative control** for it (for example "Work 9 to 5" under TIME checks that
  TIME does not fire).
* `input` — may contain any Unicode (NBSP, thin space, en dash, minus sign, combining accents,
  emoji, other scripts, line breaks).
* `expected` — NFC, no ASCII digits, no double spaces, no line breaks; the input's sentence-final
  punctuation is kept. IDEMPOTENCE vectors have `input == expected`. Every `expected`, fed back
  as input, must come out unchanged (fixed point).

All inputs are invented. They may name public products and organizations but never private
individuals; "Smith", "Müller" and "example.com" are placeholders.

## Running

```sh
python -m pytest tests/textnorm -q
```

`test_goldens.py` runs every vector (one test per vector); `test_invariants.py` checks the
normalizer invariants (no digits, non-empty output, idempotence, final punctuation, near-linear
time) over all golden inputs plus a seeded fuzz set; `test_regressions.py` pins behaviour fixed
in code review that the frozen vectors do not cover. Nothing is skipped. The Rust runtime reads
the same files in its own test suite.

Changing a vector changes the contract: bump `TEXTNORM_VERSION` in the Python package and the
runtime together.

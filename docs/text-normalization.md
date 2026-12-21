# Text normalization

Since runtime 0.4.0 every text entry point (Rust `Session::prime` and the `synthesize*` calls, C `linnet_session_prime`
and `linnet_synthesize`, and the Python, Kotlin and Swift wrappers) runs the text through a rule-based normalizer
before tokenizing it. Written forms that a reader expands in their head become the words a speaker says; letters are
never rewritten; a text that contains none of the forms below is passed on unchanged. The normalizer is deterministic,
linear in the text length and needs tens of microseconds for a sentence.

```python
model.normalize_text("The coffee costs $3.50.")            # 'The coffee costs three dollars and fifty cents.'
model.normalize_text("Am 3. März um 16:30 Uhr.")           # with set_language("de"): 'Am dritten März um sechzehn Uhr dreißig.'
```

## What is covered

The same classes exist in every language; the rules that recognise and spell them out are per language.

| class | English | German |
|---|---|---|
| CARDINAL | `3 apples` → three apples | `3 Katzen` → drei Katzen |
| ORDINAL | `1st` → first | `2. Platz` → zweiten Platz (case from the left context) |
| DECIMAL | `3.14` → three point one four | `1,5` → eins Komma fünf |
| PERCENT | `5%` → five percent | `12 Prozent`, `12 %` → zwölf Prozent |
| MONEY | `$3.50` → three dollars and fifty cents | `5 €` → fünf Euro |
| MEASURE | `1 km` → one kilometer, `5-10 km` → five to ten kilometers | `5 kg` → fünf Kilogramm |
| DATE | `May 12, 2015` → May twelfth, twenty fifteen | `3.3.2026` → dritten März zweitausendsechsundzwanzig |
| TIME | `4:05 AM` → four oh five A M | `16:30 Uhr` → sechzehn Uhr dreißig |
| YEAR | `June 2026` → June twenty twenty six | `2019` → zweitausendneunzehn |
| TELEPHONE | `(242) 228-5688` → two four two, two two eight, five six eight eight | `0151 2345678` → null eins fünf eins, zwei drei ... |
| DIGITS | `Code 007` → Code zero zero seven | `Nummer 007` → Nummer null null sieben |
| VERSION | `7.0.3` → seven point zero point three | `Industrie 4.0` → Industrie vier Punkt null |
| IDENTIFIER | `RTX 4090` → RTX forty ninety | `RTX 4090` → RTX viertausendneunzig |
| RANGE | `5-10 km`, `between 5 and 10` | `von 0 bis 9`, `zwischen 5 und 10` |
| SYMBOL | `&` → and, `+`, `=`, `°`, `½` | `§ 5` → Paragraph fünf, `&` → und |
| ELECTRONIC | `name@example.com` → name at example dot com | `name@example.com` → name at example Punkt com |

Before the classes run, a sanitizer removes HTML tags and entities, Markdown markup, zero-width characters, soft
hyphens, emoji and letters of other scripts (each with one adjacent space), maps digit shapes of other scripts to
ASCII, composes combining accents, turns `…` into `...`, typographic apostrophes into `'`, and collapses line breaks
and repeated spaces into one space. A text with nothing speakable left (for example one written entirely in another
script) is passed through untouched. After the classes run, a sentence-final dot that a span consumed is restored, a
span word at a sentence start is capitalised, and any digit run no class covered is read digit by digit, so the
tokenized text never contains a digit unless `allow_digits_passthrough` is set.

Golden vectors with one or more examples per class and language: `tests/textnorm/en.jsonl`, `tests/textnorm/de.jsonl`.
The output of the normalizer is a fixed point: feeding it back changes nothing.

## Parameters and API

| | Rust | C | Python | Kotlin | Swift |
|---|---|---|---|---|---|
| normalize (default on) | `SynthParams.normalize` | `linnet_params.normalize` | `normalize=` | `SynthParams(normalize)` | `SynthParams(normalize:)` |
| digits passthrough (default off) | `.allow_digits_passthrough` | `.allow_digits_passthrough` | `allow_digits_passthrough=` | `allowDigitsPassthrough` | `allowDigitsPassthrough:` |
| current language | `Linnet::text_language()` | `linnet_model_language()` | `Model.language` | `LinnetModel.language` | `LinnetModel.language` |
| switch language | `set_text_language(tag)` | `linnet_model_set_language()` | `set_language(tag)` | `setLanguage(tag)` | `setLanguage(_:)` |
| spoken form | `normalize_text(text, &params)` | `linnet_normalize_text()` | `normalize_text(text, ...)` | `normalizeText(text, params)` | `normalizeText(_:params:)` |
| contract version | `TEXTNORM_VERSION` | `linnet_textnorm_version()` | `__textnorm_version__` | `LinnetModel.textnormVersion` | `LinnetModel.textnormVersion` |

- **Language.** The weight file declares it (`lang` in the metadata, a BCP-47 tag; `docs/weights-format.md`). Files
  without the key, such as `weights-v1` and `weights-v2`, are English. The primary subtag picks the rules, so `en-US`
  and `en` are the same. A weight file that declares a language this runtime has no rules for loads as usual and its
  text is tokenized as given. Switching to an unknown language is an argument error (`LINNET_ERR_INVALID_ARG`,
  `ValueError`, `LinnetException`, `LinnetError.invalidArgument`; the message lists the known ones) and changes
  nothing, so synthesis never fails on the language. The switch applies to every session of the model at its next prime.
- **`normalize` off** says a text exactly as given: the way to speak a form the rules get wrong, and the way to feed
  back an edited `normalize_text` result. `Session::prime_tokens` (token ids) never normalizes.
- **`allow_digits_passthrough`** affects only digit runs that no class covered: off (the default) reads them digit by
  digit as a last resort, on leaves them as digits for the model; the classes run either way. With the shipped English
  and German rules every digit run is covered by some class, so today the flag changes nothing; it exists as a safety
  valve for a rule set that leaves digits over.
- **Contract version.** `TEXTNORM_VERSION` (`"1"`) changes when the spoken form of some input changes; the golden
  vectors are the contract. The Python reference and the Rust runtime carry the same value.

## Adding a language

The core is language-neutral; a language is data plus a small module, in both implementations.

1. **Data.** `python/linnet_tts_torch/textnorm/data/<code>/patterns.json` (where the classes begin and end: separators,
   date order, telephone shapes, range words, ...) and `lexicon.json` (month names, currencies, units, symbols,
   trigger words, and the language-free number tables the verbalizer uses). Every key is documented in
   `python/linnet_tts_torch/textnorm/data/schema.md`; the runtime embeds the same files, so a value change needs no code.
2. **Python module.** `python/linnet_tts_torch/textnorm/lang/<code>/` with `numbers.py` (digits to words),
   `hooks.py` (the seven `LangHooks` questions the core cannot answer from data: is this dot an ordinal marker, does a
   sentence start here, is this number a year, ...), `verbalizer.py` (one method per record type) and a `build()`
   function; register the code in `lang/__init__.py`. Interfaces: `lang/base.py` and
   `python/linnet_tts_torch/textnorm/README.md`.
3. **Rust module.** `runtime/linnet-tts/src/textnorm/lang/<code>/` with the same three files ported function by
   function (same names, same order of checks); add the two `include_str!` lines in `data.rs` and the code to the
   registry in `lang/mod.rs`. Port rules: `runtime/linnet-tts/src/textnorm/README.md`.
4. **Goldens.** `tests/textnorm/<code>.jsonl`, one JSON object per line with `id`, `class`, `input`, `expected`
   (`tests/textnorm/README.md`); cover every class and a few negative controls. `python -m pytest tests/textnorm -q`
   and `cd runtime && cargo test -p linnet-tts textnorm` check both implementations against them byte for byte, plus
   the invariants (no digits, non-empty, idempotent, final punctuation kept, near-linear time).
5. **Differential test.** `cd runtime && cargo build --release -p linnet-tts --example textnorm`, then
   `python3 tools/textnorm_diff.py --fuzz 20000 --seed 1`: runs every golden input and expected string, the
   regression literals and a seeded fuzz set through both implementations, for every language and both values of
   `allow_digits_passthrough`, and reports every byte difference.
6. **Weights.** A model for the language declares `lang` in its metadata (`docs/weights-format.md`), so the runtime
   picks the rules without a call from the application; until then the application calls `set_language`.

# Text normalizer (runtime port)

Rust port of the Python reference package `python/linnet_tts_torch/textnorm/`. The reference
is the specification: every function here mirrors one function there, and both implementations
must produce **the same bytes** for every vector in `tests/textnorm/*.jsonl`. When the two
disagree, the Python output is right by definition until the reference itself is changed (and
`TEXTNORM_VERSION` is bumped in both places).

```rust
use linnet_tts::textnorm::{normalize, Normalizer};

let spoken = normalize("The coffee costs $3.50.", "en", false)?;
// "The coffee costs three dollars and fifty cents."

let norm = Normalizer::new("de")?;          // tables and language module built once
let spoken = norm.normalize("Am 3. März um 16:30 Uhr.", false);
```

`normalize(text, lang, allow_digits_passthrough)` resolves a BCP-47 tag to its primary subtag,
builds the normalizer once per language (process-wide cache) and runs it. `Normalizer` is
`Send + Sync`; every call runs on private state. `TEXTNORM_VERSION` is the contract version
shared with the reference; `available_languages()` lists the registered codes (sorted).

Dependencies: `serde` + `serde_json` only (data files), nothing else. No regular expressions, no
Unicode database: every character class and case table is the explicit table of the reference.
The `include_str!` paths in `data.rs` reach outside the crate (into the Python package), so
`cargo package` would not include the tables; the crate is distributed from git, not crates.io.

## Module map

| Python (`textnorm/`)          | Rust (`src/textnorm/`)   | Stage |
|-------------------------------|--------------------------|-------|
| `__init__.py`                 | `mod.rs`                 | `Normalizer`, `normalize`, `TEXTNORM_VERSION`, `TextNormError`, render dispatch, leftover-digit safety net |
| `sanitizer.py`                | `sanitizer.rs`           | 1: markup and Unicode clean-up, `Sanitized { text, line_starts, raw_fallback }` |
| `tokens.py`                   | `tokens.rs`              | tokenizer, Latin letter ranges, simple case tables, `fold`, `is_upper`, `capitalize_first` |
| `classes.py`                  | `classes.rs`             | record types (`Num`, `Cardinal`, ... `Range`), `Record` enum, constants |
| `scanner.py`                  | `scanner.rs`             | 2: `SpanFinder` (per-language config) + `Pass` (per-call state and matchers), `right_text`, `left_words` |
| `ranges.py`                   | `ranges.rs`              | 2b: `combine_ranges` |
| `reassembly.py`               | `reassembly.rs`          | 4: `assemble` |
| `lang/base.py`, `lang/__init__.py` | `lang/mod.rs`       | `Verbalizer` and `LangHooks` traits with the reference default bodies, `SpanContext`, `DotContext`, `LanguageModule`, registry, `build_module` |
| `data/schema.md`, `data/*/*.json` | `data.rs`            | typed `Patterns` / `Lexicon` readers; the JSON files are embedded with `include_str!` from the Python package (one copy in the repository) |
| `lang/en/*`                   | `lang/en/mod.rs` (+ `numbers.rs`, `hooks.rs`, `verbalizer.rs`) | English module |
| `lang/de/*`                   | `lang/de/mod.rs` (+ `numbers.rs`, `hooks.rs`, `verbalizer.rs`) | German module |

## Port rules

1. **Function by function.** Same decomposition, same names (minus the leading underscore),
   same order of checks inside a function. A reviewer must be able to read the two files side
   by side. Do not "improve" a rule in one implementation only.
2. **Text representation.** Python indexes strings by code point. The port converts the input
   to `Vec<char>` once (in the sanitizer) and keeps every offset - token `start`/`end`,
   `line_starts`, the `RIGHT_CHARS` cap - as a code point index. Token texts are `String`s;
   slices of the sanitized text are `&[char]`. Never use byte offsets of a `str` for anything
   the reference indexes.
3. **Only the explicit tables.** `is_latin_letter`, `fold`, `is_upper`, the compose table, the
   other-script ranges and the digit blocks are copied from `tokens.py` / `sanitizer.py`. No
   `char::is_alphabetic`, no `to_lowercase()`, no Unicode normalization crate.
4. **Enums for string constants.** `SUFFIX_*`, `CASE_*`, `DOT_*`, `GUARD_*`, `Date.form`,
   `Money.position`, part kinds, `Range.joiner` and `Symbol.context` are enums whose `as_str()`
   is the reference spelling; `Time.ampm == ""` is `None`, `Num.sign == ""` is `Sign::None`.
   Data lookups built from them (`"<glyph>_<context>"`) are therefore identical.
5. **Data is read, not duplicated.** A value change in `patterns.json` / `lexicon.json` needs no
   Rust change. A new key needs a reader in `data.rs` (closed key set: `patterns.json` uses
   `deny_unknown_fields`; `lexicon.json` keeps unknown, language-free keys in `Lexicon::extra`)
   and a `schema_version` bump.
6. **Maps are unordered.** The reference walks dictionaries in insertion order and a later
   duplicate surface would win; the port uses `BTreeMap`/`HashMap`. A unit test in `data.rs`
   pins that currency surfaces are unique and that month abbreviations do not conflict, so no
   ordering is ever relied on. Keep it that way when editing the data.
7. **Integers.** The reference calls `int()` on short digit strings only (day, month, hour,
   minute, four-digit year); `scanner::int` saturates on anything longer so no path can panic.

## Adding (or porting) a language

A language is a directory `lang/<code>/` with `build() -> Result<LanguageModule, TextNormError>`,
plus its two data files in the Python package (`data/<code>/patterns.json`, `lexicon.json`).

1. Add the two `include_str!` lines for the code to `EMBEDDED` in `data.rs` and the code to
   `REGISTRY` (sorted) and the `match` in `get_language` in `lang/mod.rs`. No other core file
   changes.
2. Port `numbers.py` -> `numbers.rs` (pure functions over digit strings and the lexicon
   tables), `hooks.py` -> `hooks.rs` (`impl LangHooks`), `verbalizer.py` -> `verbalizer.rs`
   (`impl Verbalizer`). Implement exactly the methods the Python class defines; keep the trait
   defaults for everything else (they are the `base.py` defaults line by line).
3. Read the language-free lexicon keys through a `#[derive(Deserialize)]` struct and
   `lexicon.extra_as::<YourExtra>()`; read the core keys from the typed `Lexicon` fields and
   `Patterns` (`year.two_digit_year`, `year.two_digit_pivot` are the verbalizer's inputs).
4. `build()` is one call: `build_module(code, |p, l| Hooks::new(p, l), |p, l| Verb::new(p, l))`.
   Both constructors receive `Arc<Patterns>` and `Arc<Lexicon>` (the `(patterns, lexicon)` pair
   of the reference constructors).
5. Run `cargo test -p linnet-tts textnorm`; the golden test compares the vectors of every
   registered language byte for byte.

Conventions the hooks and verbalizer must honour (they are the reference's): `left` is up to two
words before the span, nearest first, dotted abbreviations keep their dot; `right` is the first
three whitespace-delimited chunks after the span on the same input line, `""` at the end; word
lists are compared exactly unless `schema.md` says the list is folded; every returned string
contains no ASCII digit and is a fixed point of the normalizer.

## Tests

```sh
cd runtime
cargo test -p linnet-tts textnorm   # unit tests + tests/textnorm_{goldens,invariants,regressions}.rs
```

* `tests/textnorm_goldens.rs` reads `tests/textnorm/<lang>.jsonl` at the repository root
  (relative to `CARGO_MANIFEST_DIR`) and asserts byte equality for every vector of every
  registered language; a language that fails to build fails the test.
* `tests/textnorm_regressions.rs` pins behaviour fixed by a review finding that the golden
  vectors do not cover (digit runs beyond 128 bits), with the same expected strings as the
  matching block of `tests/textnorm/test_regressions.py`.
* `tests/textnorm_invariants.rs` mirrors `tests/textnorm/test_invariants.py`: no digits,
  non-empty output, idempotence, final punctuation, the public API contract, and the scaling
  check `t(10 kB) / t(5 kB) < 2.5` on the same pathological shapes. The fuzz generator uses the
  Python token lists with its own PRNG, so the fuzz sets differ in content, not in shape.
* Unit tests inside the modules cover the character tables, the sanitizer passes, the data
  readers and the API contract without any language module.

### Differential test

`tools/textnorm_diff.py` runs the same inputs through the Python reference and through this
port, for every language and both values of `allow_digits_passthrough`, and prints every byte
difference. The port is driven through `examples/textnorm.rs`, a line filter that reads one JSON
string per line on stdin and writes the normalized text as one JSON string per line (so line
breaks and quotes inside the inputs round-trip). The input set is every golden `input` and
`expected` of both languages, every string literal of `tests/textnorm/test_regressions.py` and
a seeded fuzz set from the generator of `tests/textnorm/test_invariants.py`:

```sh
cd runtime && cargo build --release -p linnet-tts --example textnorm
cd .. && python3 tools/textnorm_diff.py --fuzz 20000 --seed 1 --timing
```

Zero mismatches is the requirement before a release; `--timing` adds the throughput of both
implementations (inputs per second, microseconds per character), `--lang CODE` restricts the
run, `--show K` sets how many mismatches are printed. Exit code 1 on any difference.

The language-independent stages were first validated the same way at a finer grain, on 1 241
inputs (all golden inputs of both languages, the Python fuzz set and extra markup cases):
`sanitize` (text, `line_starts`, `raw_fallback`), `tokenize`, `left_words` and `right_text` at
every token index - zero differences. The scanner, the range pass and the reassembly were then
checked on 4 158 inputs per language pair by running both implementations with the real
reference hooks and a *dump verbalizer* that renders every record and its `SpanContext` as
canonical JSON instead of words; the end-to-end strings were identical, so span boundaries,
records, contexts, consumed dots, range unification, capitalization and dot restoration all
agree. Those throwaway harnesses are not kept; the end-to-end script above is the maintained
check.

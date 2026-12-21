# Text normalizer

Turns written text into the words a speaker would say: numbers, dates, times, amounts, units,
telephone numbers, addresses, identifiers and symbols become words; markup, emoji and text in
other scripts are removed. This package is the **Python reference**; the Rust runtime
(`runtime/linnet-tts/src/textnorm/`) mirrors it function by function, and both must produce the
same bytes for `tests/textnorm/*.jsonl`.

```python
from linnet_tts_torch.textnorm import normalize

normalize("The coffee costs $3.50.", "en")
# 'The coffee costs three dollars and fifty cents.'
```

`normalize(text, lang, *, allow_digits_passthrough=False)` — `lang` is an ISO 639-1 code (a
BCP-47 tag is reduced to its primary subtag). Unknown languages raise `ValueError` listing the
available ones; a language whose module is not written yet raises `NotImplementedError`.
`Normalizer(lang)` holds the loaded tables for repeated calls. `TEXTNORM_VERSION` is the contract
version shared with the runtime; `available_languages()` lists the registered codes.

Standard library only. The package never imports the model code or any third-party package.

## Pipeline

```
text ─► sanitizer ─► tokenizer ─► span finder ─► range combinator ─► verbalizer ─► reassembly ─► text
          │              │             │                 │                 │              │
       Sanitized      [Token]        [Span]            [Span]           [str]        final string
```

1. **Sanitizer** (`sanitizer.py`) — pure text-to-text. HTML tags and entities, Markdown
   (links, emphasis, headings, list markers, code spans), line breaks (each becomes one space;
   the positions where lines started are kept for the enumerator rule), zero-width characters,
   soft hyphens, emoji and letters of other scripts (removed with one adjacent space), digit
   shapes of other scripts (mapped to ASCII), combining accents (composed from an explicit
   table — no Unicode normalization library), `…` → `...`, typographic apostrophes → `'`,
   non-breaking spaces (kept only between digits, where they are group separators). If nothing
   speakable remains the input is returned untouched (`raw_fallback`).
2. **Tokenizer** (`tokens.py`) — one linear pass into `Token(kind, text, start, end)` with kinds
   `digit` (a run of ASCII digits), `letter` (a run of Latin letters), `space`, `punct` (one
   character). Letters never mix with digits in one token, so `RTX3080` is three tokens.
3. **Span finder** (`scanner.py`) — walks the tokens left to right. At every position each class
   matcher is tried in the fixed class order; the longest match wins, ties go to the earlier
   class. A match is a `Span(start, end, record, ctx, consumed_dot)` whose `record` is one of
   the typed dataclasses in `classes.py` (`Cardinal`, `Ordinal`, `Decimal`, `Money`, `Measure`,
   `Date`, `Time`, `Year`, `Telephone`, `Digits`, `Version`, `Identifier`, `Suffixed`,
   `Symbol`, `Electronic`, ...). Everything the scanner needs to know about a language comes
   from `data/<lang>/patterns.json` + `lexicon.json` and from the seven `LangHooks` calls.
   Letters are never changed; a letter block that is not part of a span passes through as is.
4. **Range combinator** (`ranges.py`) — a second pass over the spans: two number spans joined
   by a dash or a joiner word become one `Range`; units, currencies and percent signs are
   shared across the range (`$5-10` → `five to ten dollars`); `dddd-dddd` with one year makes
   both years; a date and a bare number make an ordinal day.
5. **Verbalizer** (`lang/<code>/`) — turns each record into words. One method per record type;
   the signatures are in `lang/base.py`. Default implementations exist for `score`,
   `fraction_glyph`/`fraction_words`, `symbol`, `electronic` and `number_chain`; everything
   else is abstract.
6. **Reassembly** (`reassembly.py`) — splices the rendered spans back between the untouched
   text, inserts a space where a letter block meets a word that came from digits, restores a
   sentence-final dot that a span consumed (`15.12.` at the end of a sentence), capitalizes a
   span word at sentence start, maps the remaining non-breaking spaces to spaces and collapses
   repeated spaces.

If the output still contains an ASCII digit (a construct no class covered) and
`allow_digits_passthrough` is false, the remaining digit runs are read digit by digit as a
safety net; no digit ever reaches the acoustic model.

## Interfaces for a language module

A language is a directory `lang/<code>/` with a `build()` function returning
`LanguageModule(code, patterns, lexicon, hooks, verbalizer)`, plus its two data files. Register
it by adding the code to `_REGISTRY` in `lang/__init__.py`. No core file changes.

### `LangHooks` (`lang/base.py`)

The core asks the language seven questions it cannot answer from data alone:

| hook | question |
|---|---|
| `dot_after_number(left, right, ctx) -> str` | A number is followed by `.`: `DOT_ORDINAL` (the dot belongs to the number), `DOT_SENTENCE_END` (leave it), `DOT_ENUMERATOR` (list marker). `ctx` carries `line_start`, `n_enum_lines`, `enumerator_min_lines`. |
| `sentence_start(right) -> bool` | Does the text to the right begin a new sentence? Used to restore a consumed dot and to decide capitalization. |
| `year_context(left, right) -> bool` | Is this 1000..2999 number a year given its neighbours? |
| `attached_suffix(number, glue, chain) -> Suffix` | Letters glued to a number (`5th`, `'90s`, `80er`, `100-Meter-Lauf`, `50%ige`): classify as `Suffix(kind, ...)` or `SUFFIX_NONE`. |
| `case_hint(left, cls) -> str` | Grammatical case from the left context (`CASE_NONE`/`NOM`/`DAT`/`EIN`) for a record of class `cls` (`CLS_ORDINAL`, `CLS_DATE`, `CLS_MEASURE`, `CLS_MONEY`); default `CASE_NONE`. |
| `one_form(right) -> str` | Spoken form of a bare `1` given the word to its right (`one`; `eins`/`ein`). |
| `abbrev_guard(token, left, right) -> str` | Does this dotted word keep its dot (`GUARD_KEEP_DOT`) or end a sentence (`GUARD_SENTENCE_END`)? |

`left` is a tuple of up to two words to the left (nearest first, dotted abbreviations keep their
dot, taken from a window of twelve tokens); `right` is the first three whitespace-delimited
chunks of the input line after the span, leading spaces removed (`""` at the end of the line).

### `Verbalizer` (`lang/base.py`)

Abstract: `cardinal`, `ordinal`, `decimal`, `year`, `digits`, `percent`, `money`, `measure`,
`date`, `time`, `identifier`, `with_suffix`, `range_join(left_str, right_str, rec, ctx)`. Defaults
parameterised by the lexicon (`connectives`, `telephone_country_code`): `score`, `telephone`,
`country_code`, `version`, `digit_block`, `sign_prefix`, `fraction_glyph`, `fraction_words`,
`symbol`, `electronic`, `number_chain`. Both constructors are `(patterns, lexicon)`. Each method takes
`(record, ctx: SpanContext)` and returns a string with no digits. `SpanContext` gives the left
words, the right text, whether the span starts a line and whether the record is the right end of
a range.

### Records (`classes.py`)

Plain frozen dataclasses with string digits (`Num(digits, frac, sign, grouped, scale_exp,
scale_text)`), so that the Rust port uses the same field names. See the module docstrings.

## Tests

```sh
python -m pytest tests/textnorm -q
```

`tests/textnorm/<lang>.jsonl` are the golden vectors (byte-exact), `test_invariants.py` checks
no digits, non-empty output, idempotence, final punctuation, near-linear time (with a hard bound
on inputs that once took quadratic time) and the public API contract; `test_regressions.py` pins
behaviour fixed in code review. Nothing is skipped.

## Design rules

* No regular expressions with look-around; every matcher is an explicit loop over tokens.
* Deterministic and linear: one pass of the scanner, one pass of the range combinator.
* Letters are never rewritten (no case folding, no spelling changes) outside the sanitizer.
* Language knowledge lives in data (`data/schema.md`) and in the language module, never in the
  core.

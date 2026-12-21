# Text normalizer data tables

Each language ships two JSON files under `data/<lang>/`:

* `patterns.json` — scanner parameters: *where* a number class begins and ends.
* `lexicon.json` — word lists: *what* the scanner recognizes around numbers and *how* the
  verbalizer spells things out.

Both files are UTF-8, NFC, `schema_version` 1. The language-neutral core reads the keys listed
below; keys marked **language-free** are read only by the language module (verbalizer and hooks),
the core never looks at them, and a language may add any further key for its own use. The Rust
runtime embeds the same files, so a value change needs no code change in either implementation.

Values are the current proposal from the language specifications. Items marked *(verify)* are
to be confirmed by the language engineer against the golden vectors.

## Conventions

* "Surface" = the exact text as it appears in the input, case-sensitive unless stated otherwise.
  Surfaces that contain a trailing dot (`Mio.`, `Jan.`, `n. Chr.`) are matched with the dot.
* Lists of surfaces are matched longest-first.
* `forms` objects are opaque to the core: their keys are chosen by the language module.
* Context keys in `symbols` use the suffix `_<context>` where `<context>` is one of
  `between_numbers`, `after_number`, `after_letter`, `before_number`, `operator`.

## patterns.json

| key | type | meaning |
|---|---|---|
| `schema_version` | int | always `1` |
| `language` | str | ISO 639-1 code; must equal the directory name |
| `number.decimal_sep` | str | the decimal separator character (`"."` EN, `","` DE) |
| `number.group_seps` | list[str] | digit-group separators accepted between groups of exactly three digits (`","`/`"."`, U+00A0) |
| `number.allow_space_group_sep` | bool | a single ASCII space may separate groups of three (`1 000`); a decimal part after the group, or a line break, cancels it |
| `number.allow_leading_decimal_sep` | bool | `.5` is a decimal (`true` EN); otherwise the separator stays punctuation |
| `number.max_bare_cardinal_digits` | int | an ungrouped digit run longer than this is DIGITS, not CARDINAL (`6`) |
| `number.max_grouped_cardinal_digits` | int | a grouped number with more digits than this is DIGITS (`15`) |
| `number.dotted_min_components` | int | minimal number of components for `a.b.c` to be a VERSION without a prefix word (`3` EN; `2` DE, because `1.5` is not a decimal there) |
| `year.bare_window` | [int, int] | inclusive range of four-digit numbers read as YEAR without context (`[1500, 2099]`) |
| `year.context_window` | [int, int] | range read as YEAR only when `LangHooks.year_context` is true (`[1000, 2999]`) |
| `year.two_digit_year` | str | `"expand"` (two-digit years in dates are expanded with `two_digit_pivot`) or `"cardinal"` (read as a plain number); read by both verbalizers |
| `year.two_digit_pivot` | int | with `expand`: `00..pivot` → 20xx, `pivot+1..99` → 19xx |
| `year.non_year_operators` | list[str] | an operator glyph adjacent to the number cancels YEAR (`×`, `x`, `+`, `=`, `:`); a *letter* entry (`x`) is also the dimension operator between digits (`4x4`), spoken through `symbols["<letter>_between_numbers"]` |
| `date.order` | str | `"MDY"` or `"DMY"`: reading of ambiguous numeric dates `a/b/c` |
| `date.auto_swap` | bool | if the first field exceeds 12 and the second does not, swap the order |
| `date.numeric_separators` | list[str] | separators accepted inside numeric dates |
| `date.iso` | bool | accept `yyyy-mm-dd` |
| `date.day_month_trailing_dot` | bool | `15.12.` (day and month with dots, no year) is a date |
| `date.text_forms` | list[str] | which textual forms exist: `month_day` (`May 5`), `day_month` (`5 May`, `5. Mai`), `day_of_month` (`5th of May`) |
| `date.day_marker` | str | `"ordinal_suffix"` (`5th May`), `"dot"` (`5. Mai`) or `"none"` |
| `date.day_marker_required` | bool | a bare cardinal before a month name is **not** a date (`true` DE: `5 Mai` stays a cardinal) |
| `date.of_words` | list[str] | words between the day and the month in `day_of_month` |
| `time.separators` | list[str] | hour/minute separators (`":"`) |
| `time.dot_separator_with_suffix` | bool | `15.30 Uhr` is a time when followed by a suffix word (`true` DE) |
| `time.suffix_words` | list[str] | time suffix words (`Uhr`); EN meridiem markers live in `lexicon.ampm` |
| `money.price_dash` | bool | `5,-` / `5,–` after a number with a currency is "whole amount" (`true` DE) |
| `ordinal.suffixes` | list[str] | letter suffixes that make an ordinal (`st nd rd th` EN; empty DE, the dot is the marker); matched case-insensitively |
| `enumerator_min_lines` | int | minimal number of lines starting with `<digits>.` for the dots to be enumerators (`1` EN, `2` DE) |
| `telephone.shapes` | list[str] | shape grammar: `d` = any digit, a literal digit = itself, `?` = previous element optional, any other character = a literal separator (`"(ddd) ddd-dddd"`, `"0dd ddddddd"`) |
| `telephone.trigger_min_digits` | int | with a trigger word within two words to the left, any digit run of at least this many digits is TELEPHONE (`3`) |
| `telephone.min_digits` | int | total digits a shape-less match needs (`7`) |
| `identifier.allcaps_space_glue` | bool | `ALLCAPS 123` with a space is one identifier (`true` EN: `BMW 320`; `false` DE) |
| `version.prefixes` | list[str] | glued letters that make `v2`, `V1.0` a VERSION |
| `range.joiner_words` | list[str] | words that join two numbers into a RANGE (`to`, `bis`); matched exactly |
| `range.pair_words` | list[[str, str]] | opener/joiner pairs (`["between", "and"]`, `["zwischen", "und"]`); the opener must stand right before the left number; matched exactly, so a capitalised opener is listed as its own pair (`["Between", "and"]`) and several pairs may share a joiner |
| `electronic.schemes_dropped` | list[str] | URL prefixes removed silently before reading an address |
| `electronic.host_prefixes` | list[str] | letter blocks that mark an address when followed by `.` and a letter/digit (`www`); matched case-insensitively |

## lexicon.json

### Keys read by the core

| key | type | meaning |
|---|---|---|
| `schema_version`, `language` | | as in patterns.json |
| `months` | list[str] (12) | full month names, index 0 = January |
| `month_abbr` | dict[str, int] | abbreviation surface → month number 1..12; a surface may end with a dot (`"Jan."`) |
| `weekdays` | list[str] | full weekday names (recognized as left context of dates) |
| `weekday_abbr` | list[str] | abbreviated weekdays (optional) |
| `ampm` | dict[str, str] | meridiem surface (`am`, `p.m.`, `PM`) → `"am"` or `"pm"`; empty when the language has none. The spoken form is language-free data (EN: `ampm_spoken`) |
| `currencies` | dict[code, object] | ISO code → `{symbols: [surfaces], words: [surfaces], minor_words: [surfaces], decimal_words: [...] (optional), forms: {opaque}}`. `symbols` may stand before the amount glued or spaced (`$5`, `US$ 5`); `words` and `minor_words` are recognized after the amount; `forms` is handed to the verbalizer untouched |
| `scales` | dict[surface, object] | `{exp: int, standalone: bool}`; glued (`5k`) or spaced (`5 Mio.`) scale words; `standalone` = may follow with a space |
| `units` | dict[surface, [one, many]] | measure unit surface → spoken singular and plural |
| `units_attached_only` | list[str] | unit surfaces recognized only glued to the number (`h` EN) |
| `units_spaced_only` | list[str] | unit surfaces recognized only after a space (`s`, `l`, `g` EN — `5s` is a plural) |
| `symbols` | dict[str, str] | glyph (optionally with `_<context>`) → spoken form; the core looks up `<glyph>_<context>` first, then `<glyph>`; a glyph with no entry is silent |
| `fraction_glyph_with_whole` | dict[str, str] | tail of a fraction glyph after a whole number; the default verbalizer joins it with `connectives.and` (`2½` → `two and a half`), the DE verbalizer glues it to the bound cardinal (`einhalb`, `einviertel`, `dreiviertel`: `2¼` → `zweieinviertel`); falls back to `symbols` |
| `connectives` | dict[str, str] | words the default verbalizer methods use: `and`, `score`, `range`, `range_between`, `dotted` (between version components), `plus`, `minus`; others are language-free |
| `telephone_country_code` | str | `"digits"` (`+49` → `plus four nine`) or `"cardinal"` (`plus neunundvierzig`): reading of the country code by the default `telephone` method |
| `coordinators` | list[str] | coordinating words (`und`, `oder`, `bzw.`, `sowie`), matched exactly; the RANGE pass joins a dot-ordinal pair across them (`1. und 2.` → `Erste und zweite.`), and the DE `case_hint` looks through them (`am 15. und 16. Mai`); empty for EN |
| `electronic` | dict[str, str] | punctuation inside addresses → spoken form (`.` → `dot`); a glyph missing here is dropped |
| `year_left` | list[str] | words to the left that make a 1000..2999 number a YEAR (`in`, `since`, `Jahr`); matched case-insensitively |
| `year_right` | list[str] | words to the right that make it a YEAR (`AD`, `n. Chr.`) |
| `non_year_left` | list[str] | words to the left that cancel YEAR (`No.`, `#`, `Nr.`); matched case-insensitively |
| `non_year_right` | list[str] | words to the right that cancel YEAR (`people`, `Leute`) |
| `digits_triggers_left` | list[str] | words to the left that force digit-by-digit reading (`PIN`, `ZIP`, `PLZ`); matched case-insensitively |
| `telephone_triggers` | list[str] | words that announce a telephone number (`Tel`, `phone`, `Handy`); matched case-insensitively |
| `identifier_stoplist` | list[str] | all-caps words that are ordinary words, never identifier prefixes (`A`, `I`, `AN`) |
| `abbrev_guard` | list[str] | abbreviations whose dot does not end a sentence (`Mr.`, `Dr.`, `z. B.`); used by the default `abbrev_guard` logic of the language module |
| `abbrev_guard_before_digit` | list[str] | abbreviations that keep their dot only before a number (`No.`, `p.`) *(EN, optional)* |
| `sentence_starters` | list[str] | capitalized words that mark a sentence start after a number-final dot (DE) |

### Language-free keys (read by the language module only)

EN: `ones`, `tens`, `scale_words`, `hundred`, `ordinal_irregular`, `digit_oh`, `digit_zero`, `oclock`,
`ampm_spoken` (`am`/`pm` → `A M`/`P M`).

DE: `ones`, `one_bound`, `tens`, `hundred`, `thousand`, `and`, `scale_words`, `ordinal_stems`,
`ordinal_suffix_lt20`, `ordinal_suffix_ge20`, `ordinal_default_ending`,
`ordinal_date_default_ending`, `letters_spoken`, `one_dat`, `unit_dat_left`, `case_en`,
`case_en_prep_der`, `case_e`, `case_es`, `percent_stem` (`prozentig`), `decade_suffixes`
(`er`, `ern`).

A word may legitimately appear in several DE lists: `seit` is in `case_en` (dative before a bare
ordinal, `seit 3. Mai`), in `case_en_prep_der` (`seit der 3. Runde`), in `unit_dat_left` (`seit 1
Woche` → `seit einer Woche`) and in `year_left`; each list answers a different question.

A language may add lexicon keys freely; a lexicon key the core does not know is ignored (see
the reader contract below for `patterns.json`, whose key set is closed). The core never requires
a key that is listed as optional above (`weekday_abbr`, `abbrev_guard_before_digit`); every
other core key must be present in every language (an empty list or object is fine), which
`tests/textnorm/test_regressions.py` checks.

## Reader contract

The two implementations read the same files and must accept and reject the same tables:

* Both check `schema_version` (must be `1`) and `language` (must equal the directory name) in
  both files; a mismatch is a load error.
* `patterns.json` is a **closed** key set: every key, at every level, is listed in the table
  above. The Rust reader rejects an unknown key as a load error (`deny_unknown_fields`); the
  Python reader ignores it, so a typo would show up only in Rust. Adding a key means adding a
  reader to both implementations and bumping `schema_version`.
* `lexicon.json` is **open** at the top level: the core keys are typed, every other top-level
  key is handed to the language module unread (language-free keys). Inside a core key the
  shape is fixed (an unknown field inside `currencies.<code>` is an error in Rust, except in
  the opaque `forms`).
* `year.two_digit_year` and `year.two_digit_pivot` are required by both verbalizers; neither
  implementation has a default for them.

## Matching convention

Word lists are matched **exactly** (case-sensitive) unless the table above says otherwise: the
RANGE pass (`range.joiner_words`, `range.pair_words`, `coordinators`) and the DE hook lists
(`case_en`, `sentence_starters`, `coordinators`, ...) compare the input word as written. Where a
sentence may start with a list word, the list carries the capitalised variant as its own entry
(`Between`, `Zwischen`). The lists that are compared case-insensitively say so in their rows
(`year_left`, `non_year_left`, `non_year_right`, `digits_triggers_left`, `telephone_triggers`,
`electronic.host_prefixes`, `ordinal.suffixes`); that folding uses the simple Latin lower-case
table of `tokens.py` (no `ß` → `ss`), so list entries need no special folding.

## Changing a table

1. Edit the JSON (keep it NFC, keep lists longest-first where order matters).
2. Run `python -m pytest tests/textnorm -q`; the golden vectors are the contract.
3. The Rust runtime reads the same files from the same directory; no code change is needed for a
   value change. A new **key** needs a reader in both implementations and a `schema_version` bump.

#!/usr/bin/env python3
"""Differential test of the text normalizer: Python reference vs Rust runtime.

Runs the same inputs through ``python/linnet_tts_torch/textnorm`` (in-tree, no install needed)
and through the Rust example binary ``runtime/linnet-tts/examples/textnorm.rs`` for every
registered language and both values of ``allow_digits_passthrough``, and reports every byte
difference. The input set is:

* every ``input`` and every ``expected`` of the golden vectors ``tests/textnorm/*.jsonl``
  (each language's vectors are fed to *both* languages);
* every string literal of ``tests/textnorm/test_regressions.py`` (collected with ``ast``);
* a fixed set of digit runs of 39 to 60 digits with a unit, currency or percent sign (the
  lengths past 128 bits, where the Rust port once saturated), whatever the regression file holds;
* ``--fuzz N`` structured fuzz inputs from the generator of ``tests/textnorm/test_invariants.py``
  (its own small generator when that module cannot be imported, e.g. without pytest).

Build the binary first::

    cd runtime && cargo build --release -p linnet-tts --example textnorm

then::

    python3 tools/textnorm_diff.py --fuzz 20000 --seed 1 --timing

Exit code 1 when any output differs (or the binary fails), 0 otherwise. Standard library only;
Python 3.10 or newer.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_DIR = ROOT / "python"
TESTS_DIR = ROOT / "tests" / "textnorm"
DEFAULT_RUST_BIN = ROOT / "runtime" / "target" / "release" / "examples" / "textnorm"
BUILD_CMD = "cd runtime && cargo build --release -p linnet-tts --example textnorm"

if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from linnet_tts_torch.textnorm import TEXTNORM_VERSION, Normalizer, available_languages  # noqa: E402


# ------------------------------------------------------------------------------- input sets
def golden_strings() -> list[str]:
    out: list[str] = []
    for path in sorted(TESTS_DIR.glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                out.append(row["input"])
                out.append(row["expected"])
    return out


def regression_strings() -> list[str]:
    """Every string literal of test_regressions.py: inputs, expected outputs and a few labels.
    All of them are legitimate normalizer inputs, so none is filtered out."""
    path = TESTS_DIR / "test_regressions.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
    return out


# Digit runs past 128 bits (39 digits and more), always in the input set.
_LONG_DIGIT_RUNS = [
    "9" * 39 + " km", "1234567890123456789012345678901234567890 km", "1234567890123456789012345678901234567890 €",
    "$1234567890123456789012345678901234567890.50", "1234567890123456789012345678901234567890 %",
    "1234567890123456789012345678901234567890%", "am 1234567890123456789012345678901234567890. Mai",
    "1234567890123456789012345678901234567890er", "1234567890123456789012345678901234567890th",
    "1" + "0" * 59 + " Mio.", "1" + "0" * 59 + " million",
]

_OWN_TOKENS = [
    "0", "7", "12", "42", "100", "1999", "2026", "12345", "3.5", "0,75", "1.000", "10,000", "1/2",
    "24/7", "1920x1080", "5%", "$5", "€10", "£3.50", "5€", "10 km", "5kg", "20 °C", "1st", "2nd",
    "3rd", "4th", "3.", "No. 5", "Nr. 7", "v1.0.3", "10:30", "15.30 Uhr", "4pm", "2024-05-17",
    "17.05.2024", "May 5", "5. Mai", "1990s", "80er", "+49 30 1234567", "555-1234", "x", "to",
    "bis", "von", "and", "und", "the", "der", "am", "um", "COVID-19", "MP3", "A4", "a@b.com",
    "www.example.com", "5-10", "10–20", "5 - 3 = 2", "−5", "½", "m²", "§ 5", "#1", "&", "...",
    "Hello", "Hallo", "Welt", "Äpfel", "café", " ", "\n", "😀", "мир",
]
_OWN_SEPARATORS = [" "] * 8 + ["", ", ", ". ", "\n"]
_OWN_FINALS = ["", ".", "!", "?", "...", " "]


def _own_fuzz(seed: int, count: int) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(count):
        n = rng.randint(1, 7)
        text = ""
        for k in range(n):
            if k:
                text += rng.choice(_OWN_SEPARATORS)
            text += rng.choice(_OWN_TOKENS)
        out.append(text + rng.choice(_OWN_FINALS))
    return out


def fuzz_strings(seed: int, count: int) -> tuple[list[str], str]:
    if count <= 0:
        return [], "none"
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))
    try:
        import test_invariants  # noqa: PLC0415

        return test_invariants._fuzz_inputs(seed, count), "test_invariants._fuzz_inputs"
    except Exception:  # pytest missing, or the module changed shape
        return _own_fuzz(seed, count), "built-in generator"


def dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in items:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ------------------------------------------------------------------------------- runners
def run_python(norm: Normalizer, inputs: list[str], passthrough: bool) -> list[str]:
    return [norm.normalize(t, allow_digits_passthrough=passthrough) for t in inputs]


def run_rust(binary: Path, lang: str, inputs: list[str], passthrough: bool) -> list[str]:
    argv = [str(binary), lang] + (["--digits-passthrough"] if passthrough else [])
    payload = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in inputs).encode("utf-8")
    proc = subprocess.run(argv, input=payload, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.decode("utf-8", "replace"))
        raise RuntimeError(f"{binary.name} {lang} exited with {proc.returncode}")
    lines = proc.stdout.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != len(inputs):
        raise RuntimeError(f"{binary.name} {lang}: {len(lines)} output lines for {len(inputs)} inputs")
    return [json.loads(line) for line in lines]


def show(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


# ------------------------------------------------------------------------------- timing
def time_python(norm: Normalizer, inputs: list[str], repeats: int) -> float:
    run_python(norm, inputs, False)  # warm-up
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_python(norm, inputs, False)
        best = min(best, time.perf_counter() - t0)
    return best


def time_rust(binary: Path, lang: str, inputs: list[str], repeats: int) -> float:
    """Best wall-clock time of the binary over ``inputs`` minus the best time of an empty run
    (process start + language build), so the figure is the normalizer itself."""
    payload = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in inputs).encode("utf-8")
    argv = [str(binary), lang]

    def once(data: bytes) -> float:
        t0 = time.perf_counter()
        subprocess.run(argv, input=data, capture_output=True, check=True)
        return time.perf_counter() - t0

    once(payload)  # warm-up (page cache)
    empty = min(once(b"") for _ in range(repeats))
    full = min(once(payload) for _ in range(repeats))
    return max(full - empty, 1e-9)


# ------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rust-bin", type=Path, default=DEFAULT_RUST_BIN, help=f"Rust example binary (default {DEFAULT_RUST_BIN.relative_to(ROOT)})")
    ap.add_argument("--fuzz", type=int, default=0, metavar="N", help="number of structured fuzz inputs (default 0)")
    ap.add_argument("--seed", type=int, default=1, metavar="S", help="fuzz seed (default 1)")
    ap.add_argument("--lang", action="append", metavar="CODE", help="language to test (repeatable; default: all registered)")
    ap.add_argument("--show", type=int, default=20, metavar="K", help="mismatches to print (default 20)")
    ap.add_argument("--timing", action="store_true", help="also report throughput of both implementations")
    ap.add_argument("--timing-repeats", type=int, default=3, metavar="R", help="repeats per timing figure (default 3)")
    args = ap.parse_args()

    if not args.rust_bin.is_file():
        print(f"Rust binary not found: {args.rust_bin}\nbuild it with:  {BUILD_CMD}", file=sys.stderr)
        return 2

    langs = tuple(args.lang) if args.lang else available_languages()

    golden = golden_strings()
    regress = regression_strings()
    fuzz, fuzz_source = fuzz_strings(args.seed, args.fuzz)
    inputs = dedupe(golden + regress + _LONG_DIGIT_RUNS + fuzz)
    chars = sum(len(t) for t in inputs)
    print(f"textnorm differential test  (TEXTNORM_VERSION {TEXTNORM_VERSION}, languages: {', '.join(langs)})")
    print(f"inputs: {len(golden)} golden strings + {len(regress)} regression literals + {len(_LONG_DIGIT_RUNS)} long digit runs"
          f" + {len(fuzz)} fuzz ({fuzz_source}, seed {args.seed}) -> {len(inputs)} distinct, {chars} characters")
    print(f"rust binary: {args.rust_bin}")
    print()

    header = f"{'lang':<6}{'passthrough':<13}{'inputs':>8}{'match':>8}{'mismatch':>10}"
    print(header)
    print("-" * len(header))
    total_mismatch = 0
    failures: list[tuple[str, bool, str, str, str]] = []
    norms = {lang: Normalizer(lang) for lang in langs}
    for lang in langs:
        for passthrough in (False, True):
            py = run_python(norms[lang], inputs, passthrough)
            try:
                rs = run_rust(args.rust_bin, lang, inputs, passthrough)
            except RuntimeError as e:
                print(f"{lang:<6}{str(passthrough):<13}{len(inputs):>8}{'-':>8}{'ERROR':>10}  {e}")
                total_mismatch += len(inputs)
                continue
            bad = [(t, a, b) for t, a, b in zip(inputs, py, rs) if a != b]
            total_mismatch += len(bad)
            failures.extend((lang, passthrough, t, a, b) for t, a, b in bad)
            print(f"{lang:<6}{str(passthrough):<13}{len(inputs):>8}{len(inputs) - len(bad):>8}{len(bad):>10}")
    print("-" * len(header))
    print(f"total mismatches: {total_mismatch}")

    if failures:
        print()
        print(f"first {min(args.show, len(failures))} of {len(failures)} mismatches (input / python / rust):")
        for lang, passthrough, t, a, b in failures[: args.show]:
            flag = " --digits-passthrough" if passthrough else ""
            print(f"[{lang}{flag}]")
            print(f"  input:  {show(t)}")
            print(f"  python: {show(a)}")
            print(f"  rust:   {show(b)}")

    if args.timing:
        print()
        print("timing (allow_digits_passthrough=False; best of "
              f"{args.timing_repeats}; Rust = binary wall time minus an empty run)")
        theader = f"{'lang':<6}{'impl':<8}{'inputs/s':>12}{'us/char':>10}{'ms total':>10}"
        print(theader)
        print("-" * len(theader))
        for lang in langs:
            t_py = time_python(norms[lang], inputs, args.timing_repeats)
            t_rs = time_rust(args.rust_bin, lang, inputs, args.timing_repeats)
            for name, secs in (("python", t_py), ("rust", t_rs)):
                print(f"{lang:<6}{name:<8}{len(inputs) / secs:>12.0f}{secs * 1e6 / chars:>10.3f}{secs * 1e3:>10.1f}")
            print(f"{lang:<6}{'ratio':<8}{t_py / t_rs:>12.1f}x")
        print("-" * len(theader))

    return 1 if total_mismatch else 0


if __name__ == "__main__":
    sys.exit(main())

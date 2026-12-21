//! Golden vectors of the text normalizer: `tests/textnorm/<lang>.jsonl` at the repository
//! root, shared with the Python reference. Every vector must come out byte-identical.

use std::path::{Path, PathBuf};

use linnet_tts::textnorm::{available_languages, Normalizer};

#[derive(serde::Deserialize)]
struct Vector {
    id: String,
    class: String,
    input: String,
    expected: String,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repository root")
}

fn load_vectors(lang: &str) -> Vec<Vector> {
    let path = repo_root().join("tests/textnorm").join(format!("{lang}.jsonl"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str::<Vector>(line).unwrap_or_else(|e| panic!("{}: {e}: {line}", path.display())))
        .collect()
}

fn check_language(lang: &str) {
    let vectors = load_vectors(lang);
    assert!(!vectors.is_empty(), "no vectors for {lang}");
    let norm = Normalizer::new(lang).unwrap_or_else(|e| panic!("{lang}: {e}"));
    let mut failures = Vec::new();
    for v in &vectors {
        let got = norm.normalize(&v.input, false);
        if got != v.expected {
            failures.push(format!("{} ({}): {:?} -> {:?} != {:?}", v.id, v.class, v.input, got, v.expected));
        }
    }
    assert!(
        failures.is_empty(),
        "{lang}: {} of {} golden vectors differ:\n{}",
        failures.len(),
        vectors.len(),
        failures.join("\n")
    );
}

#[test]
fn textnorm_golden_vectors_en() {
    check_language("en");
}

#[test]
fn textnorm_golden_vectors_de() {
    check_language("de");
}

#[test]
fn textnorm_every_registered_language_has_vectors() {
    for lang in available_languages() {
        let vectors = load_vectors(lang);
        assert!(!vectors.is_empty(), "no vectors for {lang}");
        let mut ids = std::collections::HashSet::new();
        for v in &vectors {
            assert!(ids.insert(v.id.clone()), "duplicate id {}", v.id);
            assert!(v.id.starts_with(&format!("{lang}-{}-", v.class.to_lowercase())), "{}", v.id);
            assert!(!v.expected.chars().any(|c| c.is_ascii_digit()), "{}: digits in expected", v.id);
            assert!(!v.expected.contains("  ") && !v.expected.contains('\n'), "{}: whitespace in expected", v.id);
            if v.class == "IDEMPOTENCE" {
                assert_eq!(v.input, v.expected, "{}: IDEMPOTENCE vector must be a fixed point", v.id);
            }
        }
    }
}

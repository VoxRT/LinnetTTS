//! Text normalization inside the synthesis path: `Session::prime` (and so
//! every `synthesize*`) tokenizes `Linnet::normalize_text(text, params)`,
//! `normalize: false` tokenizes the text as given, `prime_tokens` is
//! untouched, the language setter fails only on unknown codes, and the C
//! API mirrors all of it. The model-dependent tests look up the weights
//! like `golden.rs` (`local/` of the repository or `LINNET_WEIGHTS_FP16`,
//! `LINNET_TOKENIZER`, `LINNET_VOICE`) and skip when they are absent.
//!
//! `normalizer_overhead` prints the per-text cost of the normalizer on the
//! 17 end-to-end English sentences tagged GATE in the golden set
//! (`cargo test --release --test normalize_in_session -- --nocapture`); it
//! needs no weights.

use std::ffi::{c_char, CStr, CString};
use std::path::{Path, PathBuf};
use std::time::Instant;

use linnet_tts::c_api::{
    linnet_default_params, linnet_model_free, linnet_model_language, linnet_model_load, linnet_model_set_language,
    linnet_normalize_text, linnet_params, linnet_textnorm_version, LINNET_ERR_BUFFER_TOO_SMALL, LINNET_ERR_INVALID_ARG,
    LINNET_OK,
};
use linnet_tts::textnorm::Normalizer;
use linnet_tts::{Linnet, Session, SynthParams, VoiceLatents, DEFAULT_TEXT_LANGUAGE, TEXTNORM_VERSION};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn input(env: &str, default_rel: &str) -> Option<PathBuf> {
    let p = std::env::var(env).map(PathBuf::from).unwrap_or_else(|_| repo_root().join(default_rel));
    if p.exists() {
        Some(p)
    } else {
        eprintln!("SKIPPED: {} not found (set {env}); run with -- --nocapture to see this", p.display());
        None
    }
}

fn assets() -> Option<(PathBuf, PathBuf, PathBuf)> {
    Some((
        input("LINNET_WEIGHTS_FP16", "local/linnet-en-35m.fp16.safetensors")?,
        input("LINNET_TOKENIZER", "local/tokenizer.model")?,
        input("LINNET_VOICE", "local/voices/linnet-en-f1.npy")?,
    ))
}

/// The `GATE` vectors of `tests/textnorm/en.jsonl`: the 17 end-to-end
/// sentences tagged GATE in the golden set.
fn gate_texts() -> Vec<String> {
    let path = repo_root().join("tests/textnorm/en.jsonl");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let out: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|v| v["class"] == "GATE")
        .map(|v| v["input"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(out.len(), 17, "expected the 17 GATE sentences");
    out
}

#[test]
fn params_default_to_normalization_on() {
    let p = SynthParams::default();
    assert!(p.normalize);
    assert!(!p.allow_digits_passthrough);
    assert_eq!(DEFAULT_TEXT_LANGUAGE, "en");
    assert_eq!(TEXTNORM_VERSION, "1");
    let v = unsafe { CStr::from_ptr(linnet_textnorm_version()) };
    assert_eq!(v.to_str().unwrap(), TEXTNORM_VERSION);
}

/// `prime(text)` runs the prefix on the tokens of the normalized text and
/// nothing else: with the same seed, the audio equals `prime` of the
/// normalized text with normalization off, and differs from the raw text
/// with normalization off. `prime_tokens` bypasses the normalizer.
#[test]
fn prime_tokenizes_the_normalized_text() {
    let Some((w, t, v)) = assets() else { return };
    let model = Linnet::load(w, t).unwrap();
    let voice = VoiceLatents::load(v).unwrap();
    assert_eq!(model.text_language(), "en", "v1/v2 weights declare no lang: en");
    assert!(model.text_normalizer().is_some());
    let on = SynthParams { max_frames: 6, seed: 3, threads: 1, ..SynthParams::default() };
    let off = SynthParams { normalize: false, ..on };
    let raw = "I have 2 cats.";
    let spoken = model.normalize_text(raw, &on);
    assert_eq!(spoken, "I have two cats.");
    assert_eq!(model.normalize_text(raw, &off), raw);
    assert_ne!(model.tokenize(raw), model.tokenize(&spoken));

    let a = model.synthesize(raw, &voice, on).unwrap();
    let b = model.synthesize(&spoken, &voice, off).unwrap();
    let c = model.synthesize(raw, &voice, off).unwrap();
    assert_eq!(a, b, "normalized prime must equal priming the normalized text verbatim");
    assert_ne!(a, c, "normalization off must tokenize the raw text");

    // The same through a session, re-primed, and through prime_tokens (which
    // takes the ids as given: the raw ids reproduce the raw audio).
    let mut s = Session::new(&model, &voice, on).unwrap();
    s.prime(raw).unwrap();
    assert_eq!(s.collect(), a);
    s.prime_tokens(&model.tokenize(raw)).unwrap();
    assert_eq!(s.collect(), c);
    s.prime_tokens(&model.tokenize(&spoken)).unwrap();
    assert_eq!(s.collect(), a);

    // Text that is already spoken-form is left alone: same audio either way.
    let plain = "Hello there.";
    assert_eq!(model.normalize_text(plain, &on), plain);
    assert_eq!(model.synthesize(plain, &voice, on).unwrap(), model.synthesize(plain, &voice, off).unwrap());

    // Digits passthrough keeps digits the rules did not cover.
    let through = SynthParams { allow_digits_passthrough: true, ..on };
    assert!(!model.normalize_text("Call 911 now", &on).contains(char::is_numeric));
    assert_eq!(model.normalize_text("Call 911 now", &through), model.normalize_text("Call 911 now", &on));

    // Language override: unknown codes fail here and change nothing;
    // a known one switches the rules for later primes.
    assert!(model.set_text_language("tlh").is_err());
    assert_eq!(model.text_language(), "en");
    model.set_text_language("de-AT").unwrap();
    assert_eq!(model.text_language(), "de-AT");
    assert_eq!(model.normalize_text("Ich habe 2 Katzen.", &on), "Ich habe zwei Katzen.");
    let mut s = Session::new(&model, &voice, on).unwrap();
    s.prime("Ich habe 2 Katzen.").unwrap();
    let de = s.collect();
    assert_eq!(de, model.synthesize("Ich habe zwei Katzen.", &voice, off).unwrap());
    model.set_text_language("en").unwrap();
    assert_eq!(model.text_language(), "en");
}

#[test]
fn c_api_normalizes_and_switches_language() {
    let Some((w, t, _)) = assets() else { return };
    let w = CString::new(w.to_str().unwrap()).unwrap();
    let t = CString::new(t.to_str().unwrap()).unwrap();
    unsafe {
        let mut model = std::ptr::null_mut();
        assert_eq!(linnet_model_load(w.as_ptr(), t.as_ptr(), &mut model), LINNET_OK);
        let mut p = linnet_params {
            temp: 0.0,
            cfg: 0.0,
            eos_threshold: 0.0,
            max_frames: 0,
            seed: 0,
            normalize: 0,
            allow_digits_passthrough: 1,
        };
        linnet_default_params(model, &mut p);
        assert_eq!((p.normalize, p.allow_digits_passthrough), (1, 0));
        assert_eq!(CStr::from_ptr(linnet_model_language(model)).to_str().unwrap(), "en");

        let text = CString::new("Call me at 5 pm").unwrap();
        let mut need = 0usize;
        // Size query, then the buffer: NUL included in the count.
        assert_eq!(
            linnet_normalize_text(model, text.as_ptr(), std::ptr::null(), std::ptr::null_mut(), 0, &mut need),
            LINNET_ERR_BUFFER_TOO_SMALL
        );
        let want = "Call me at five P M";
        assert_eq!(need, want.len() + 1);
        let mut buf = vec![0 as c_char; need];
        assert_eq!(linnet_normalize_text(model, text.as_ptr(), std::ptr::null(), buf.as_mut_ptr(), buf.len(), &mut need), LINNET_OK);
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), want);
        let mut small = vec![0 as c_char; need - 1];
        assert_eq!(
            linnet_normalize_text(model, text.as_ptr(), std::ptr::null(), small.as_mut_ptr(), small.len(), &mut need),
            LINNET_ERR_BUFFER_TOO_SMALL
        );
        // normalize = 0 passes the text through.
        p.normalize = 0;
        let mut buf = vec![0 as c_char; 64];
        assert_eq!(linnet_normalize_text(model, text.as_ptr(), &p, buf.as_mut_ptr(), buf.len(), &mut need), LINNET_OK);
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "Call me at 5 pm");

        let bad = CString::new("tlh").unwrap();
        assert_eq!(linnet_model_set_language(model, bad.as_ptr()), LINNET_ERR_INVALID_ARG);
        assert_eq!(CStr::from_ptr(linnet_model_language(model)).to_str().unwrap(), "en");
        let de = CString::new("de").unwrap();
        assert_eq!(linnet_model_set_language(model, de.as_ptr()), LINNET_OK);
        assert_eq!(CStr::from_ptr(linnet_model_language(model)).to_str().unwrap(), "de");
        let text = CString::new("Es kostet 3 Euro.").unwrap();
        assert_eq!(linnet_normalize_text(model, text.as_ptr(), std::ptr::null(), buf.as_mut_ptr(), buf.len(), &mut need), LINNET_OK);
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "Es kostet drei Euro.");
        linnet_model_free(model);
    }
}

/// Cost of the normalizer per text, release build, on the 17 GATE sentences
/// (visible with `--nocapture`). Not an assertion beyond "well under a
/// millisecond": the synthesis step it precedes takes tens of milliseconds.
#[test]
fn normalizer_overhead() {
    let t0 = Instant::now();
    let norm = Normalizer::new("en").unwrap();
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;
    let texts = gate_texts();
    let digits = ["I have 2 cats.", "Call me at 5 pm", "The meeting is on March 3rd at 4:30 pm.", "It costs $3.50 or 12%."];
    let iters = 200;
    for t in &texts {
        let _ = norm.normalize(t, false); // warm
    }
    let mut per_text = Vec::new();
    for t in &texts {
        let t0 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(norm.normalize(std::hint::black_box(t), false));
        }
        per_text.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    let mean = per_text.iter().sum::<f64>() / per_text.len() as f64;
    let max = per_text.iter().cloned().fold(0.0, f64::max);
    let min = per_text.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut with_digits = Vec::new();
    for t in digits {
        let t0 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(norm.normalize(std::hint::black_box(t), false));
        }
        with_digits.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    println!(
        "normalizer: build {build_ms:.2} ms; 17 GATE sentences {mean:.1} us/text (min {min:.1}, max {max:.1}); texts with numbers {:?} us",
        with_digits.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>()
    );
    assert!(max < 1000.0, "normalizer took {max:.0} us on one GATE sentence");
}

/// Rewrite the `__metadata__` of a safetensors image in memory: `set`
/// replaces or adds one key.
fn with_metadata(image: &[u8], key: &str, value: &str) -> Vec<u8> {
    let n = u64::from_le_bytes(image[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&image[8..8 + n]).unwrap();
    header["__metadata__"][key] = serde_json::Value::String(value.to_string());
    let text = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::with_capacity(image.len() + 128);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(&text);
    out.extend_from_slice(&image[8 + n..]);
    out
}

/// Weights that name their tokenizer (`tokenizer_sha256`) load with that
/// file and refuse any other; weights without the key accept it.
#[test]
fn tokenizer_hash_is_checked_at_load() {
    let Some((w, t, _)) = assets() else { return };
    let image = std::fs::read(&w).unwrap();
    let tok = std::fs::read(&t).unwrap();
    let right = linnet_tts::sha256::hex(&linnet_tts::sha256::sha256(&tok));

    Linnet::from_bytes(with_metadata(&image, "tokenizer_sha256", &right), &tok).expect("matching hash loads");

    let wrong = format!("{}{}", &right[1..], &right[..1]);
    let err = Linnet::from_bytes(with_metadata(&image, "tokenizer_sha256", &wrong), &tok).err().expect("mismatch refused");
    let msg = err.to_string();
    assert!(msg.contains("tokenizer_sha256") && msg.contains(&wrong), "{msg}");
    assert!(matches!(err, linnet_tts::Error::Invalid(_)), "{msg}");

    // A tokenizer image that differs by one byte in a piece string: same piece count, different hash.
    let mut other = tok.clone();
    let pos = other.len() / 2;
    other[pos] ^= 0x01;
    let e = Linnet::from_bytes(with_metadata(&image, "tokenizer_sha256", &right), &other)
        .err()
        .expect("altered tokenizer refused");
    assert!(matches!(e, linnet_tts::Error::Invalid(_) | linnet_tts::Error::Format(_)), "{e}");
}

//! C ABI. Opaque handles for the model, a voice and a session; status
//! codes instead of exceptions; caller-owned output buffers. The header
//! `include/linnet_tts.h` mirrors these declarations.
//!
//! Ownership: every `*_load` / `*_new` returns a handle that the matching
//! `*_free` releases; the library never hands out memory the caller must
//! free. A session keeps a pointer to the model it was created from; the
//! model must outlive the session. A session handle is single-threaded;
//! distinct handles may be used from different threads, one model may
//! serve any number of sessions concurrently, and a voice may be prepared
//! (`linnet_voice_prepare`, which replaces its state under a lock) while
//! other threads create sessions from it.
//!
//! Panics never cross the boundary: each fallible entry point catches
//! them and returns `LINNET_ERR_INTERNAL`. The message of the most recent error on
//! the calling thread is available through `linnet_last_error`.

#![allow(clippy::missing_safety_doc)]
#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int};
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, OnceLock};

use crate::error::Error;
use crate::session::{Linnet, Session, SynthParams, VoiceState};
use crate::voice::VoiceLatents;

pub const LINNET_OK: c_int = 0;
/// A pointer argument was null or a value out of range.
pub const LINNET_ERR_INVALID_ARG: c_int = -1;
/// A file could not be read.
pub const LINNET_ERR_IO: c_int = -2;
/// The file is not a container this runtime understands.
pub const LINNET_ERR_FORMAT: c_int = -3;
/// The container parsed but the model topology is wrong.
pub const LINNET_ERR_SHAPE: c_int = -4;
/// The output buffer is too small; `*out_written` holds the required size.
pub const LINNET_ERR_BUFFER_TOO_SMALL: c_int = -5;
/// Internal failure (caught panic).
pub const LINNET_ERR_INTERNAL: c_int = -6;

/// Sampling parameters; pass null for the defaults. Fill a struct of your
/// own with `linnet_default_params` first, so that fields added later
/// (such as the two text-normalization switches) carry their defaults.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct linnet_params {
    pub temp: f32,
    pub cfg: f32,
    pub eos_threshold: f32,
    pub max_frames: u32,
    pub seed: u64,
    /// Non-zero: run the text normalizer before tokenizing (default 1).
    pub normalize: c_int,
    /// Non-zero: leave digit runs the normalizer did not cover as digits
    /// instead of reading them digit by digit (default 0).
    pub allow_digits_passthrough: c_int,
}

/// Opaque model handle.
pub struct linnet_model {
    inner: Linnet,
    /// C copy of `inner.text_language()`, handed out by
    /// `linnet_model_language`; replaced by `linnet_model_set_language`.
    language: Mutex<CString>,
}

impl linnet_model {
    fn new(inner: Linnet) -> *mut linnet_model {
        let language = Mutex::new(CString::new(inner.text_language()).unwrap_or_default());
        Box::into_raw(Box::new(linnet_model { inner, language }))
    }
}

/// Opaque voice handle: the latents plus, after `linnet_voice_prepare`,
/// the trunk state of the voice prefix for one model.
pub struct linnet_voice {
    inner: VoiceLatents,
    state: Mutex<Option<VoiceState>>,
}

impl linnet_voice {
    fn new(inner: VoiceLatents) -> *mut linnet_voice {
        Box::into_raw(Box::new(linnet_voice { inner, state: Mutex::new(None) }))
    }

    /// A session for `m`: from the prepared state when it is `m`'s, else
    /// from the latents (the audio is the same either way).
    fn session<'m>(&self, m: &'m Linnet, p: SynthParams) -> crate::error::Result<Session<'m>> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match st.as_ref() {
            Some(s) if s.is_for(m) => Session::with_voice_state(m, s, p),
            _ => Session::new(m, &self.inner, p),
        }
    }
}

/// Opaque session handle. The `'static` lifetime is a promise made by the
/// caller: the model outlives the session.
pub struct linnet_session {
    inner: Session<'static>,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: &str) {
    let c = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

fn status_of(e: &Error) -> c_int {
    set_error(&e.to_string());
    match e {
        Error::Io(_) => LINNET_ERR_IO,
        Error::Format(_) => LINNET_ERR_FORMAT,
        Error::Shape(_) => LINNET_ERR_SHAPE,
        Error::Invalid(_) => LINNET_ERR_INVALID_ARG,
    }
}

fn guard(f: impl FnOnce() -> c_int) -> c_int {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(s) => s,
        Err(_) => {
            set_error("internal error");
            LINNET_ERR_INTERNAL
        }
    }
}

unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

/// The C parameters carry no thread count: a session keeps the model's
/// current setting (`linnet_set_threads`).
unsafe fn params_or_default(p: *const linnet_params, model: &Linnet) -> SynthParams {
    let threads = model.threads();
    if p.is_null() {
        return SynthParams { threads, ..SynthParams::default() };
    }
    let p = &*p;
    SynthParams {
        temp: p.temp,
        cfg: p.cfg,
        max_frames: p.max_frames as usize,
        eos_threshold: p.eos_threshold,
        seed: p.seed,
        threads,
        normalize: p.normalize != 0,
        allow_digits_passthrough: p.allow_digits_passthrough != 0,
    }
}

/// Fill `out` with the defaults of `model`: temp 0.3, max_frames 300,
/// seed 0, normalize 1, allow_digits_passthrough 0, and the `cfg` /
/// `eos_threshold` its weight file declares.
#[no_mangle]
pub unsafe extern "C" fn linnet_default_params(model: *const linnet_model, out: *mut linnet_params) {
    if model.is_null() || out.is_null() {
        return;
    }
    let p = (*model).inner.default_params();
    *out = linnet_params {
        temp: p.temp,
        cfg: p.cfg,
        eos_threshold: p.eos_threshold,
        max_frames: p.max_frames as u32,
        seed: p.seed,
        normalize: p.normalize as c_int,
        allow_digits_passthrough: p.allow_digits_passthrough as c_int,
    };
}

/// Version string of the library (static, do not free).
#[no_mangle]
pub extern "C" fn linnet_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// Version of the text normalizer's contract (the golden vectors it
/// reproduces; static, do not free). Changes when the spoken form of some
/// input changes.
#[no_mangle]
pub extern "C" fn linnet_textnorm_version() -> *const c_char {
    static VERSION: OnceLock<CString> = OnceLock::new();
    VERSION
        .get_or_init(|| CString::new(crate::textnorm::TEXTNORM_VERSION).unwrap_or_default())
        .as_ptr()
}

/// Message of the most recent error on this thread (static until the
/// next call on the same thread; do not free).
#[no_mangle]
pub extern "C" fn linnet_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Load weights (safetensors) and tokenizer (SentencePiece `.model`).
#[no_mangle]
pub unsafe extern "C" fn linnet_model_load(
    weights_path: *const c_char,
    tokenizer_path: *const c_char,
    out_model: *mut *mut linnet_model,
) -> c_int {
    guard(|| {
        let (Some(w), Some(t)) = (cstr(weights_path), cstr(tokenizer_path)) else {
            set_error("null or non-UTF-8 path");
            return LINNET_ERR_INVALID_ARG;
        };
        if out_model.is_null() {
            set_error("out_model is null");
            return LINNET_ERR_INVALID_ARG;
        }
        match Linnet::load(w, t) {
            Ok(m) => {
                *out_model = linnet_model::new(m);
                LINNET_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// Language the text normalizer runs for: the `lang` the weight file
/// declares (`en` when it declares none) or what
/// `linnet_model_set_language` set. The string belongs to the model and
/// stays valid until the next `linnet_model_set_language` on it or
/// `linnet_model_free`; do not free. Null on a null handle.
#[no_mangle]
pub unsafe extern "C" fn linnet_model_language(model: *const linnet_model) -> *const c_char {
    if model.is_null() {
        return core::ptr::null();
    }
    (*model).language.lock().unwrap_or_else(|e| e.into_inner()).as_ptr()
}

/// Normalize text for `lang` (BCP-47; the primary subtag picks the rules)
/// from now on, for every session of the model at its next prime. An
/// unknown language is `LINNET_ERR_INVALID_ARG` (see `linnet_last_error`
/// for the list) and changes nothing: synthesis never fails on the
/// language. Not safe against a concurrent `linnet_model_language` reader
/// of the same model (the string it returned is replaced).
#[no_mangle]
pub unsafe extern "C" fn linnet_model_set_language(model: *mut linnet_model, lang: *const c_char) -> c_int {
    guard(|| {
        if model.is_null() {
            set_error("model is null");
            return LINNET_ERR_INVALID_ARG;
        }
        let Some(l) = cstr(lang) else {
            set_error("lang is null or not UTF-8");
            return LINNET_ERR_INVALID_ARG;
        };
        let m = &*model;
        match m.inner.set_text_language(l) {
            Ok(()) => {
                *m.language.lock().unwrap_or_else(|e| e.into_inner()) =
                    CString::new(m.inner.text_language()).unwrap_or_default();
                LINNET_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// The text `linnet_session_prime` / `linnet_synthesize` would tokenize
/// for `text` under `params` (null = defaults: normalization on, digits
/// read out): the normalizer's output, or `text` itself when
/// `params->normalize` is 0. Written NUL-terminated into `out` (capacity
/// `cap` bytes); `*out_written` always receives the size including the
/// NUL, and when it exceeds `cap` the status is
/// `LINNET_ERR_BUFFER_TOO_SMALL` and nothing is written, so `out = NULL,
/// cap = 0` queries the size. Pure and cheap (tens of microseconds for a
/// sentence); feed the result back with `normalize = 0` to say exactly
/// that.
#[no_mangle]
pub unsafe extern "C" fn linnet_normalize_text(
    model: *const linnet_model,
    text: *const c_char,
    params: *const linnet_params,
    out: *mut c_char,
    cap: usize,
    out_written: *mut usize,
) -> c_int {
    guard(|| {
        if model.is_null() || out_written.is_null() || (out.is_null() && cap > 0) {
            set_error("model/out_written is null, or out is null with cap > 0");
            return LINNET_ERR_INVALID_ARG;
        }
        let Some(t) = cstr(text) else {
            set_error("text is null or not UTF-8");
            return LINNET_ERR_INVALID_ARG;
        };
        let p = params_or_default(params, &(*model).inner);
        let spoken = (*model).inner.normalize_text(t, &p);
        let bytes = spoken.as_bytes();
        *out_written = bytes.len() + 1;
        if bytes.len() + 1 > cap {
            set_error("output buffer too small");
            return LINNET_ERR_BUFFER_TOO_SMALL;
        }
        let dst = core::slice::from_raw_parts_mut(out as *mut u8, bytes.len() + 1);
        dst[..bytes.len()].copy_from_slice(bytes);
        dst[bytes.len()] = 0;
        LINNET_OK
    })
}

/// Release a model. Null is ignored. All sessions created from the model
/// must have been freed first.
#[no_mangle]
pub unsafe extern "C" fn linnet_model_free(model: *mut linnet_model) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

/// Output sample rate in Hz (0 on a null handle).
#[no_mangle]
pub unsafe extern "C" fn linnet_sample_rate(model: *const linnet_model) -> u32 {
    if model.is_null() {
        return 0;
    }
    (*model).inner.sample_rate()
}

/// Threads the model uses from now on: 1 = single-threaded, 0 = automatic
/// (fast cores, at most 4). Applies to sessions created before and after
/// the call; the audio is identical for every value. Negative is invalid.
#[no_mangle]
pub unsafe extern "C" fn linnet_set_threads(model: *mut linnet_model, threads: c_int) -> c_int {
    guard(|| {
        if model.is_null() || threads < 0 {
            set_error("model is null or threads < 0");
            return LINNET_ERR_INVALID_ARG;
        }
        (*model).inner.set_threads(threads as usize);
        LINNET_OK
    })
}

/// Threads the model currently uses (0 on a null handle).
#[no_mangle]
pub unsafe extern "C" fn linnet_threads(model: *const linnet_model) -> c_int {
    if model.is_null() {
        return 0;
    }
    (*model).inner.threads() as c_int
}

/// Largest chunk `linnet_session_step` can write (samples per LM step).
#[no_mangle]
pub unsafe extern "C" fn linnet_samples_per_step(model: *const linnet_model) -> usize {
    if model.is_null() {
        return 0;
    }
    (*model).inner.samples_per_step()
}

/// Load `[T, 48]` voice latents from a `.npy` file.
#[no_mangle]
pub unsafe extern "C" fn linnet_voice_load(path: *const c_char, out_voice: *mut *mut linnet_voice) -> c_int {
    guard(|| {
        let Some(p) = cstr(path) else {
            set_error("null or non-UTF-8 path");
            return LINNET_ERR_INVALID_ARG;
        };
        if out_voice.is_null() {
            set_error("out_voice is null");
            return LINNET_ERR_INVALID_ARG;
        }
        match VoiceLatents::load(p) {
            Ok(v) => {
                *out_voice = linnet_voice::new(v);
                LINNET_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// Build a voice from an in-memory `[frames × dim]` f32 buffer. The width
/// is checked against the model when a session is created (a voice is not
/// tied to a model here).
#[no_mangle]
pub unsafe extern "C" fn linnet_voice_from_latents(
    latents: *const f32,
    frames: usize,
    dim: usize,
    out_voice: *mut *mut linnet_voice,
) -> c_int {
    guard(|| {
        if latents.is_null() || out_voice.is_null() || frames == 0 || dim == 0 {
            set_error("latents/out_voice is null or frames/dim is 0");
            return LINNET_ERR_INVALID_ARG;
        }
        let Some(n) = frames.checked_mul(dim) else {
            set_error("frames * dim overflows");
            return LINNET_ERR_INVALID_ARG;
        };
        let data = core::slice::from_raw_parts(latents, n).to_vec();
        match VoiceLatents::from_vec(data, dim) {
            Ok(v) => {
                *out_voice = linnet_voice::new(v);
                LINNET_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// Release a voice. Null is ignored.
#[no_mangle]
pub unsafe extern "C" fn linnet_voice_free(voice: *mut linnet_voice) {
    if !voice.is_null() {
        drop(Box::from_raw(voice));
    }
}

/// Run the voice through `model` once ([`Linnet::voice_state`]) and keep
/// the result in the voice handle, so that sessions created from it for
/// that model (`linnet_session_new`, `linnet_synthesize`) skip the voice
/// part of the prime pass; the first chunk then costs the text rows plus
/// one step. The audio is identical. Tied to `model`: another model uses
/// the voice unprepared. Preparing again replaces the state. Safe against
/// concurrent session creation from the same voice.
#[no_mangle]
pub unsafe extern "C" fn linnet_voice_prepare(model: *const linnet_model, voice: *mut linnet_voice) -> c_int {
    guard(|| {
        if model.is_null() || voice.is_null() {
            set_error("model or voice is null");
            return LINNET_ERR_INVALID_ARG;
        }
        match (*model).inner.voice_state(&(*voice).inner) {
            Ok(s) => {
                *(*voice).state.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
                LINNET_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// 1 when `linnet_voice_prepare` ran for `model`, else 0 (also on null handles).
#[no_mangle]
pub unsafe extern "C" fn linnet_voice_is_prepared(model: *const linnet_model, voice: *const linnet_voice) -> c_int {
    if model.is_null() || voice.is_null() {
        return 0;
    }
    let st = (*voice).state.lock().unwrap_or_else(|e| e.into_inner());
    st.as_ref().is_some_and(|s| s.is_for(&(*model).inner)) as c_int
}

/// Create a session for `voice`. `params` may be null (defaults). The
/// model must stay alive until `linnet_session_free`. A voice prepared for
/// this model (`linnet_voice_prepare`) starts the session with the voice
/// prefix in place.
#[no_mangle]
pub unsafe extern "C" fn linnet_session_new(
    model: *const linnet_model,
    voice: *const linnet_voice,
    params: *const linnet_params,
    out_session: *mut *mut linnet_session,
) -> c_int {
    guard(|| {
        if model.is_null() || voice.is_null() || out_session.is_null() {
            set_error("model, voice or out_session is null");
            return LINNET_ERR_INVALID_ARG;
        }
        let m: &'static Linnet = &(*model).inner;
        let p = params_or_default(params, m);
        match (*voice).session(m, p) {
            Ok(s) => {
                *out_session = Box::into_raw(Box::new(linnet_session { inner: s }));
                LINNET_OK
            }
            Err(e) => status_of(&e),
        }
    })
}

/// Release a session. Null is ignored.
#[no_mangle]
pub unsafe extern "C" fn linnet_session_free(session: *mut linnet_session) {
    if !session.is_null() {
        drop(Box::from_raw(session));
    }
}

/// Start an utterance: normalize `text` (UTF-8, NUL-terminated) per the
/// session's params (`linnet_normalize_text`), tokenize it and run the
/// prefix. May be called again on the same session for a new text; the
/// voice part of the prefix is kept, so a re-prime runs only the text
/// rows.
#[no_mangle]
pub unsafe extern "C" fn linnet_session_prime(session: *mut linnet_session, text: *const c_char) -> c_int {
    guard(|| {
        if session.is_null() {
            set_error("session is null");
            return LINNET_ERR_INVALID_ARG;
        }
        let Some(t) = cstr(text) else {
            set_error("text is null or not UTF-8");
            return LINNET_ERR_INVALID_ARG;
        };
        match (*session).inner.prime(t) {
            Ok(()) => LINNET_OK,
            Err(e) => status_of(&e),
        }
    })
}

/// Next chunk of audio into `out_pcm` (capacity `cap` samples, at least
/// `linnet_samples_per_step`, checked before the step runs so that no
/// chunk is lost). `*out_written` receives the number of samples
/// written; 0 means the utterance is finished (or the session was never
/// primed).
#[no_mangle]
pub unsafe extern "C" fn linnet_session_step(
    session: *mut linnet_session,
    out_pcm: *mut f32,
    cap: usize,
    out_written: *mut usize,
) -> c_int {
    guard(|| {
        if session.is_null() || out_written.is_null() || (out_pcm.is_null() && cap > 0) {
            set_error("session/out_written is null, or out_pcm is null with cap > 0");
            return LINNET_ERR_INVALID_ARG;
        }
        *out_written = 0;
        let s = &mut (*session).inner;
        if cap < s.samples_per_step() {
            set_error("output buffer must hold at least linnet_samples_per_step samples");
            return LINNET_ERR_INVALID_ARG;
        }
        let Some(chunk) = s.step() else {
            return LINNET_OK;
        };
        debug_assert!(chunk.len() <= cap);
        core::slice::from_raw_parts_mut(out_pcm, chunk.len()).copy_from_slice(chunk);
        *out_written = chunk.len();
        LINNET_OK
    })
}

/// Whole utterance into `out_pcm` (capacity `cap`). `*out_written` always
/// receives the full length; when it exceeds `cap` the status is
/// `LINNET_ERR_BUFFER_TOO_SMALL` and nothing is written, so
/// `out_pcm = NULL, cap = 0` only reports the size (the audio is still
/// synthesized).
#[no_mangle]
pub unsafe extern "C" fn linnet_synthesize(
    model: *const linnet_model,
    voice: *const linnet_voice,
    text: *const c_char,
    params: *const linnet_params,
    out_pcm: *mut f32,
    cap: usize,
    out_written: *mut usize,
) -> c_int {
    guard(|| {
        if model.is_null() || voice.is_null() || out_written.is_null() || (out_pcm.is_null() && cap > 0) {
            set_error("model/voice/out_written is null, or out_pcm is null with cap > 0");
            return LINNET_ERR_INVALID_ARG;
        }
        let Some(t) = cstr(text) else {
            set_error("text is null or not UTF-8");
            return LINNET_ERR_INVALID_ARG;
        };
        let p = params_or_default(params, &(*model).inner);
        let wav = match (*voice).session(&(*model).inner, p).and_then(|mut s| {
            s.prime(t)?;
            Ok(s.collect())
        }) {
            Ok(w) => w,
            Err(e) => return status_of(&e),
        };
        *out_written = wav.len();
        if wav.len() > cap {
            set_error("output buffer too small");
            return LINNET_ERR_BUFFER_TOO_SMALL;
        }
        if !wav.is_empty() {
            core::slice::from_raw_parts_mut(out_pcm, wav.len()).copy_from_slice(&wav);
        }
        LINNET_OK
    })
}

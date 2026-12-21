import CLinnetTTS
import Foundation

/// Loaded weights and tokenizer.
///
/// The model is immutable apart from ``threads`` and its text ``language`` and may be shared by any number of
/// threads and sessions. A session holds a strong reference to its model, so the weights live as long
/// as any session does. Loading takes a few hundred milliseconds; keep it and the synthesis
/// calls off the main thread.
///
/// Audio is mono Float32 at ``sampleRate`` (24 kHz), in `[-1, 1]`.
public final class LinnetModel: @unchecked Sendable {
    let handle: OpaquePointer

    /// Output sample rate in Hz (24000).
    public let sampleRate: Int
    /// Guidance weight the weight file declares (2.0 for the v1 weights, 1.0 when guidance is baked in); used when
    /// `SynthParams.cfg` is `nil`.
    public let defaultCfg: Float
    /// End-of-speech threshold the weight file declares; used when `SynthParams.eosThreshold` is `nil`.
    public let defaultEosThreshold: Float
    /// Samples produced per LM step (two codec frames, 1920 = 80 ms). Largest chunk a session returns.
    public let samplesPerStep: Int
    /// Delay compensated by a streaming session, in samples (720): the first chunk is this much
    /// shorter and the final chunk is this many zeros (see `docs/streaming-contract.md`).
    public let outputDelay = 720
    /// Width of one LM latent and of a voice row (48).
    public let latentDim = 48

    /// Load `weightsPath` (safetensors, fp16 or fp32) and `tokenizerPath` (SentencePiece `.model`).
    public init(weightsPath: String, tokenizerPath: String) throws {
        var h: OpaquePointer?
        try check(linnet_model_load(weightsPath, tokenizerPath, &h))
        guard let h else { throw LinnetError.internalError("model handle is null") }
        handle = h
        sampleRate = Int(linnet_sample_rate(h))
        samplesPerStep = Int(linnet_samples_per_step(h))
        var p = linnet_params()
        linnet_default_params(h, &p)
        defaultCfg = p.cfg
        defaultEosThreshold = p.eos_threshold
    }

    public convenience init(weightsURL: URL, tokenizerURL: URL) throws {
        try self.init(weightsPath: weightsURL.path, tokenizerPath: tokenizerURL.path)
    }

    deinit {
        linnet_model_free(handle)
    }

    /// Version of the native runtime.
    public static var version: String { String(cString: linnet_version()) }

    /// Version of the text normalizer's contract (the golden vectors it reproduces; `"1"` today).
    public static var textnormVersion: String { String(cString: linnet_textnorm_version()) }

    /// Language the text normalizer runs for, a BCP-47 tag: the `lang` the weight file declares (`"en"` when it
    /// declares none, as the v1 and v2 releases) or what ``setLanguage(_:)`` set.
    public var language: String { String(cString: linnet_model_language(handle)) }

    /// Normalize text for `lang` (a BCP-47 tag; its primary subtag picks the rules, so `"en-US"` and `"en"` are
    /// the same) from now on, in sessions created before and after the call, at their next prime. A language this
    /// library has no rules for throws ``LinnetError/invalidArgument(_:)`` (the message lists the known ones) and
    /// changes nothing.
    public func setLanguage(_ lang: String) throws {
        try check(linnet_model_set_language(handle, lang))
    }

    /// The text ``synthesize(text:voice:params:)`` and ``LinnetSession/prime(text:)`` tokenize for `text` under
    /// `params`: the text as given when `SynthParams.normalize` is off, otherwise the normalizer's output for
    /// ``language`` (numbers, dates, times, money, units and the like spelled out; see
    /// `docs/text-normalization.md`). Pure and cheap. To say exactly a text of your own, pass it with
    /// `normalize: false`.
    public func normalizeText(_ text: String, params: SynthParams = SynthParams()) throws -> String {
        var p = params.cParams
        var written = 0
        // First call sizes the result (out = nil, cap = 0 reports the size including the NUL).
        let rc = linnet_normalize_text(handle, text, &p, nil, 0, &written)
        if rc != LinnetError.bufferTooSmall("").code { try check(rc) }
        var buf = [UInt8](repeating: 0, count: max(written, 1))
        try buf.withUnsafeMutableBufferPointer { out in
            try out.withMemoryRebound(to: CChar.self) { cout in
                try check(linnet_normalize_text(handle, text, &p, cout.baseAddress, cout.count, &written))
            }
        }
        return String(decoding: buf[0..<max(written - 1, 0)], as: UTF8.self)
    }

    /// Threads the model uses: set 1 for single-threaded, 0 for automatic (one thread on
    /// iOS/macOS, where a second core does not pay off); the getter returns the resolved count. The audio is identical for
    /// every value; only the speed changes. Applies to existing and future sessions; change it
    /// between utterances, not while a session steps.
    public var threads: Int {
        get { Int(linnet_threads(handle)) }
        set {
            precondition(newValue >= 0, "threads must be >= 0")
            _ = linnet_set_threads(handle, Int32(newValue))
        }
    }

    /// Load `[T, 48]` latents from a NumPy `.npy` file and ``prepare(voice:)`` them for this model.
    public func loadVoice(path: String) throws -> Voice {
        let v = try Voice.load(path: path)
        if v.dim != latentDim {
            throw LinnetError.invalidArgument("voice latents have width \(v.dim), the model expects \(latentDim)")
        }
        try prepare(voice: v)
        return v
    }

    public func loadVoice(url: URL) throws -> Voice { try loadVoice(path: url.path) }

    /// Run `voice` through the model once and keep the result in the voice, so that sessions
    /// created from it for this model (``session(voice:params:)``, ``synthesize(text:voice:params:)``)
    /// skip the voice part of the prime pass: the first chunk then costs the text rows plus one
    /// step instead of the whole prefix. The audio is identical. Costs about one prime pass over
    /// the voice, keeps about 2 MB per voice, and is tied to this model instance: a voice holds one
    /// state, so preparing it for another model replaces the state and the first model falls back
    /// to the latents. ``loadVoice(path:)`` calls it for you (and therefore runs the model),
    /// ``Voice/init(latents:frames:dim:)`` and ``Voice/load(path:)`` do not.
    public func prepare(voice: Voice) throws {
        try check(linnet_voice_prepare(handle, voice.handle))
    }

    /// True when `voice` was prepared for this model.
    public func isPrepared(voice: Voice) -> Bool {
        linnet_voice_is_prepared(handle, voice.handle) != 0
    }

    /// Whole utterance in one call. Blocks for the full synthesis; the result is
    /// `steps * samplesPerStep` samples and equals the concatenation of the chunks a
    /// ``LinnetSession`` with the same `params` produces.
    public func synthesize(text: String, voice: Voice, params: SynthParams = SynthParams()) throws -> [Float] {
        threads = params.threads
        var p = params.cParams
        var cap = params.maxFrames * samplesPerStep
        while true {
            var out = [Float](repeating: 0, count: cap)
            var written = 0
            let rc = out.withUnsafeMutableBufferPointer { buf in
                linnet_synthesize(handle, voice.handle, text, &p, buf.baseAddress, buf.count, &written)
            }
            withExtendedLifetime(voice) {}
            if rc == LinnetError.bufferTooSmall("").code, written > cap {
                cap = written
                continue
            }
            try check(rc)
            out.removeSubrange(written...)
            return out
        }
    }

    /// Streaming session bound to `voice`. Call ``LinnetSession/prime(text:)`` before stepping.
    public func session(voice: Voice, params: SynthParams = SynthParams()) throws -> LinnetSession {
        threads = params.threads
        var p = params.cParams
        var h: OpaquePointer?
        try check(linnet_session_new(handle, voice.handle, &p, &h))
        guard let h else { throw LinnetError.internalError("session handle is null") }
        return LinnetSession(handle: h, model: self, voice: voice)
    }
}

import CLinnetTTS

/// Sampling parameters of one utterance (same defaults as the C, Python and Kotlin APIs).
public struct SynthParams: Equatable, Sendable {
    /// Variance of the flow start noise; 0 is deterministic.
    public var temp: Float
    /// Classifier-free guidance weight; 1 disables the unconditional stream (one trunk pass per step).
    /// `nil` = the value the weight file declares (2.0 for the v1 weights, 1.0 for weights with guidance
    /// baked in); see `LinnetModel.defaultCfg`.
    public var cfg: Float?
    /// Upper bound on LM steps (80 ms each); 300 = 24 s.
    public var maxFrames: Int
    /// Stop when the end-of-speech logit exceeds this value; `nil` = the value the weight file declares.
    public var eosThreshold: Float?
    /// Seed of the noise generator; the same seed gives the same audio.
    public var seed: UInt64
    /// Threads the model uses while this utterance runs: 1 = single-threaded, 0 = automatic
    /// (one thread on iOS/macOS, where a second core does not pay off). Applied to the model when the session is created
    /// (`LinnetModel.threads`). The audio is identical for every value.
    public var threads: Int
    /// Run the text through the model's text normalizer before tokenizing (numbers, dates, money, units and the
    /// like are spelled out in the model's language; see `LinnetModel.normalizeText(_:params:)`). `false`
    /// tokenizes the text as given.
    public var normalize: Bool
    /// With `normalize`: leave digit runs the normalizer's rules did not cover as digits instead of reading them
    /// digit by digit. `false` = the tokenized text never contains a digit.
    public var allowDigitsPassthrough: Bool

    public init(
        temp: Float = 0.3,
        cfg: Float? = nil,
        maxFrames: Int = 300,
        eosThreshold: Float? = nil,
        seed: UInt64 = 0,
        threads: Int = 0,
        normalize: Bool = true,
        allowDigitsPassthrough: Bool = false
    ) {
        precondition(maxFrames >= 1, "maxFrames must be >= 1")
        precondition(threads >= 0, "threads must be >= 0")
        precondition(temp >= 0 && temp.isFinite, "temp must be finite and >= 0")
        precondition(cfg == nil || cfg!.isFinite, "cfg must be finite")
        precondition(eosThreshold == nil || eosThreshold!.isFinite, "eosThreshold must be finite")
        self.temp = temp
        self.cfg = cfg
        self.maxFrames = maxFrames
        self.eosThreshold = eosThreshold
        self.seed = seed
        self.threads = threads
        self.normalize = normalize
        self.allowDigitsPassthrough = allowDigitsPassthrough
    }

    var cParams: linnet_params {
        linnet_params(
            temp: temp, cfg: cfg ?? .nan, eos_threshold: eosThreshold ?? .nan, max_frames: UInt32(maxFrames), seed: seed,
            normalize: normalize ? 1 : 0, allow_digits_passthrough: allowDigitsPassthrough ? 1 : 0
        )
    }
}

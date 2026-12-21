package com.voxrt.linnet

/**
 * Sampling parameters of one utterance (same defaults as the Python and C APIs).
 *
 * @property temp variance of the flow start noise; 0 is deterministic.
 * @property cfg classifier-free guidance weight; 1 disables the unconditional stream (one trunk
 *   pass per step). `null` = the value the weight file declares (2.0 for the v1 weights, 1.0 for
 *   weights with guidance baked in); see [LinnetModel.defaultCfg].
 * @property maxFrames upper bound on LM steps (80 ms each); 300 = 24 s.
 * @property eosThreshold stop when the end-of-speech logit exceeds this value; `null` = the value
 *   the weight file declares; see [LinnetModel.defaultEosThreshold].
 * @property seed seed of the noise generator; the same seed gives the same audio.
 * @property threads threads the model uses while this session runs: 1 = single-threaded,
 *   0 = automatic (the fast cores, at most 4). The audio is identical for every value.
 * @property normalize run the text through the model's text normalizer before tokenizing
 *   (numbers, dates, money, units and the like are spelled out in the model's language; see
 *   [LinnetModel.normalizeText]). `false` tokenizes the text as given.
 * @property allowDigitsPassthrough with [normalize]: leave digit runs the normalizer's rules did not
 *   cover as digits instead of reading them digit by digit. `false` = the tokenized text never
 *   contains a digit.
 */
data class SynthParams(
    val temp: Float = 0.3f,
    val cfg: Float? = null,
    val maxFrames: Int = 300,
    val eosThreshold: Float? = null,
    val seed: Long = 0L,
    val threads: Int = 0,
    val normalize: Boolean = true,
    val allowDigitsPassthrough: Boolean = false,
) {
    init {
        require(maxFrames >= 1) { "maxFrames must be >= 1" }
        require(threads >= 0) { "threads must be >= 0" }
        require(temp >= 0f && temp.isFinite()) { "temp must be finite and >= 0" }
        require(cfg == null || cfg.isFinite()) { "cfg must be finite" }
        require(eosThreshold == null || eosThreshold.isFinite()) { "eosThreshold must be finite" }
    }
}

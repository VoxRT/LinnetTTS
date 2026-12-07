package com.voxrt.linnet

import java.io.File

/**
 * Loaded weights and tokenizer.
 *
 * The model is immutable and may be shared by any number of threads and sessions; the only
 * rule is not to call [close] while another thread is still using it (sessions created from
 * the model keep the weights alive on their own, so closing the model before its sessions is
 * safe). Loading takes a few hundred milliseconds and should happen off the main thread.
 *
 * Audio is mono float32 at [sampleRate] (24 kHz), in `[-1, 1]`.
 */
class LinnetModel private constructor(handle: Long) : AutoCloseable {
    /** Load `weightsPath` (safetensors, fp16 or fp32) and `tokenizerPath` (SentencePiece `.model`). */
    constructor(weightsPath: String, tokenizerPath: String) : this(LinnetNative.modelLoad(weightsPath, tokenizerPath))

    constructor(weights: File, tokenizer: File) : this(weights.absolutePath, tokenizer.absolutePath)

    @Volatile
    private var handle: Long = handle

    internal val nativeHandle: Long
        get() = handle.also { check(it != 0L) { "LinnetModel is closed" } }

    /** Output sample rate in Hz. */
    val sampleRate: Int = LinnetNative.sampleRate(nativeHandle)

    /** Guidance weight the weight file declares (2.0 for the v1 weights, 1.0 when guidance is baked in); used when [SynthParams.cfg] is null. */
    val defaultCfg: Float = LinnetNative.defaultCfg(nativeHandle)

    /** End-of-speech threshold the weight file declares; used when [SynthParams.eosThreshold] is null. */
    val defaultEosThreshold: Float = LinnetNative.defaultEosThreshold(nativeHandle)

    /** Samples produced per LM step (two codec frames, 1920 = 80 ms). Largest chunk a session returns. */
    val samplesPerStep: Int = LinnetNative.samplesPerStep(nativeHandle)

    /** Width of one LM latent and of a voice row (48). */
    val latentDim: Int = LinnetNative.latentDim(nativeHandle)

    /** Delay compensated by the streaming session, in samples (720): the first chunk is this much shorter. */
    val outputDelay: Int = LinnetNative.outputDelay(nativeHandle)

    /** SentencePiece token ids of [text]. */
    fun tokenize(text: String): IntArray = LinnetNative.tokenize(nativeHandle, text)

    /**
     * Load `[T, latentDim]` latents from a `.npy` file, check the width against the model and
     * [prepare] the voice for it.
     */
    fun loadVoice(path: String): Voice = prepareOrClose(checkVoice(Voice.load(path)))

    fun loadVoice(file: File): Voice = loadVoice(file.absolutePath)

    /** Parse a `.npy` image from memory, check the width against the model and [prepare] the voice. */
    fun voiceFromNpy(npy: ByteArray): Voice = prepareOrClose(checkVoice(Voice.fromNpy(npy)))

    private fun prepareOrClose(v: Voice): Voice {
        try {
            prepare(v)
        } catch (e: Throwable) {
            v.close()
            throw e
        }
        return v
    }

    private fun checkVoice(v: Voice): Voice {
        if (v.dim != latentDim) {
            val d = v.dim
            v.close()
            throw LinnetException(LinnetException.INVALID_ARG, "voice latents have width $d, the model expects $latentDim")
        }
        return v
    }

    /**
     * Run [voice] through the model once and keep the result in the voice, so that sessions created
     * from it for this model ([session], [synthesize]) skip the voice part of the prime pass: the
     * first chunk then costs the text rows plus one step instead of the whole prefix. The audio is
     * identical. Costs about one prime pass over the voice, keeps about 2 MB per voice, and is tied to
     * this model instance: a voice holds one state, so preparing it for another model replaces the
     * state and the first model falls back to the latents. [loadVoice] and [voiceFromNpy] call it for
     * you (they therefore run the model and may throw for that reason too); [Voice.load],
     * [Voice.fromNpy] and [Voice.fromLatents] do not. Returns [voice].
     */
    fun prepare(voice: Voice): Voice {
        LinnetNative.voicePrepare(nativeHandle, voice.nativeHandle)
        return voice
    }

    /** True when [voice] was prepared for this model. */
    fun isPrepared(voice: Voice): Boolean = LinnetNative.voiceIsPrepared(nativeHandle, voice.nativeHandle)

    /**
     * Whole utterance in one call. Blocks for the full synthesis; the result is
     * `frames * samplesPerStep` samples and equals the concatenation of the chunks a
     * [LinnetSession] with the same [params] produces.
     */
    @JvmOverloads
    fun synthesize(text: String, voice: Voice, params: SynthParams = SynthParams()): FloatArray =
        LinnetNative.synthesize(
            nativeHandle, voice.nativeHandle, text,
            params.temp, params.cfg ?: Float.NaN, params.maxFrames, params.eosThreshold ?: Float.NaN, params.seed, params.threads,
        )

    /** Streaming session bound to [voice]. Call [LinnetSession.prime] before stepping. */
    @JvmOverloads
    fun session(voice: Voice, params: SynthParams = SynthParams()): LinnetSession =
        LinnetSession(
            LinnetNative.sessionNew(
                nativeHandle, voice.nativeHandle,
                params.temp, params.cfg ?: Float.NaN, params.maxFrames, params.eosThreshold ?: Float.NaN, params.seed, params.threads,
            ),
            samplesPerStep,
        )

    /** Release the weights. Sessions already created stay usable. Idempotent. */
    override fun close() {
        val h = handle
        handle = 0L
        if (h != 0L) LinnetNative.modelFree(h)
    }

    override fun toString() =
        if (handle == 0L) "LinnetModel(closed)"
        else "LinnetModel(sampleRate=$sampleRate, samplesPerStep=$samplesPerStep, latentDim=$latentDim)"

    companion object {
        /** Version of the native runtime. */
        @JvmStatic
        val version: String
            get() = LinnetNative.version()

        /**
         * Build a model from in-memory images, e.g. `assets.open("linnet-en-35m.fp16.safetensors").readBytes()`.
         * The weights are copied once more on the native side; for the 83 MB fp16 file prefer copying the
         * assets to `filesDir` on first run and using the path constructor.
         */
        @JvmStatic
        fun fromBytes(weights: ByteArray, tokenizer: ByteArray): LinnetModel =
            LinnetModel(LinnetNative.modelFromBytes(weights, tokenizer))
    }
}

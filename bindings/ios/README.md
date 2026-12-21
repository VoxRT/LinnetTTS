# LinnetTTS for iOS

Swift package `LinnetTTS` over the C API of the Rust runtime in `runtime/linnet-tts`, shipped as a static
`LinnetTTS.xcframework`, plus a one-screen SwiftUI sample. On-device, streaming, 24 kHz, fp16 weights; the API
mirrors the Kotlin and Python packages one to one. The xcframework also carries a macOS slice so that `swift build` and
`swift test` work on an Apple-silicon host; macOS is not a supported product.

```swift
import LinnetTTS

let model = try LinnetModel(weightsPath: weights, tokenizerPath: tokenizer)   // a few hundred ms, off the main thread
let voice = try model.loadVoice(path: voicePath)                               // [T, 48] float32 .npy

let audio: [Float] = try model.synthesize(text: "Hello there.", voice: voice,
                                          params: SynthParams(temp: 0.3, seed: 0))   // cfg from the weights (model.defaultCfg)

let session = try model.session(voice: voice, params: SynthParams(seed: 0))   // streaming, 80 ms per step
let player = try LinnetPlayer(sampleRate: model.sampleRate)                    // AVAudioEngine + AVAudioPlayerNode
try session.prime(text: "Streaming gives the first chunk after one step.")
while let chunk = try session.step() { try player.write(chunk) }               // nil = finished
player.drain()
```

| Swift | Kotlin | Python |
|---|---|---|
| `LinnetModel(weightsPath:tokenizerPath:)`, `LinnetModel(weightsURL:tokenizerURL:)` | `LinnetModel(weightsPath, tokenizerPath)` | `Model(weights, tokenizer)` |
| `.sampleRate`, `.samplesPerStep`, `.outputDelay`, `.latentDim`, `LinnetModel.version` | same | same |
| `.threads` (get/set; 0 = automatic, getter returns the resolved count) | `SynthParams.threads` | `threads=` |
| `.language`, `.setLanguage(_:)`, `.normalizeText(_:params:)`, `LinnetModel.textnormVersion` | `language`, `setLanguage`, `normalizeText`, `LinnetModel.textnormVersion` | `language`, `set_language`, `normalize_text`, `__textnorm_version__` |
| `.loadVoice(path:)`, `.loadVoice(url:)` (both prepare the voice), `.prepare(voice:)`, `.isPrepared(voice:)`, `Voice.load(path:)`, `Voice(latents:frames:dim:)`, `.frames`, `.dim` | `loadVoice`, `prepare`, `isPrepared`, `Voice.load`, `Voice.fromLatents` | `load_voice`, `prepare_voice`, `is_prepared`, `Voice.from_array` |
| `.synthesize(text:voice:params:) -> [Float]` | `synthesize(text, voice, params)` | `synthesize(...)` |
| `.session(voice:params:) -> LinnetSession`; `.prime(text:)`, `.step() -> [Float]?`, `.step(into:) -> Int`, `.remaining()`, `.finished`, `.chunksEmitted` | `session`, `prime`, `step`, `stepInto`, `chunks`, `finished` | `session`, `prime`, `step`, iteration, `finished` |
| `SynthParams(temp:cfg:maxFrames:eosThreshold:seed:threads:normalize:allowDigitsPassthrough:)` | `SynthParams(...)` | keywords |
| `LinnetError` (`.invalidArgument`, `.io`, `.format`, `.shape`, `.bufferTooSmall`, `.internalError`; `.code`, `.message`) | `LinnetException(code, message)` | `IOError` / `ValueError` |
| `LinnetPlayer(sampleRate:bufferMillis:)`: `.write(_:)`, `.drain()`, `.stop()`, `.prewarm()`, `.timing` | `AudioTrackPlayer` (`write`, `drain`, `stopNow`, `prewarm`, `timing`) | - |

Not in the C API, hence not here: `tokenize`, `latent()`, `frames`. `outputDelay` (720) and `latentDim` (48) are
constants of the streaming contract.

**Text normalization.** `prime` and `synthesize` run the text through a rule-based normalizer for the model's
language before tokenizing it: numbers, dates, times, money, units and the like are spelled out (`model.language`,
from the weight file; `"en"` for the v1 and v2 weights). `try model.normalizeText(text)` returns what the model will
say; `SynthParams(normalize: false)` says a text exactly as given; `SynthParams(allowDigitsPassthrough: true)` leaves
digit runs no rule covered as digits instead of reading them one by one (a safety valve: the shipped rules cover every
digit run, so today it changes nothing); `try model.setLanguage("de")` switches the
rules (a BCP-47 tag; `LinnetError.invalidArgument` for a language without rules, nothing changes).
`LinnetModel.textnormVersion` is the normalizer's contract version. See `docs/text-normalization.md`. The xcframework
of this version is required: the 0.3.x binary lacks `linnet_normalize_text` and the two new `linnet_params` fields.

**Prepared voices.** `loadVoice` runs the voice through the model once and keeps the result in the `Voice`, so sessions
created from it (and `synthesize`) skip the voice part of the prime pass: the first chunk then costs the text rows plus
one step. `Voice.load(path:)` and `Voice(latents:frames:dim:)` do not know the model; call `model.prepare(voice:)` on
those. Once per voice, about one prime pass over the voice (39 ms on an Apple M5 core), 2 MB per voice; the audio is
identical. A re-primed session keeps the voice as well. See `bindings/README.md`, "Prepared voices".

Chunk layout follows `docs/streaming-contract.md`: the first chunk is `samplesPerStep - outputDelay` samples
(1200), later ones `samplesPerStep` (1920), the last one `outputDelay` (720) zeros, and the concatenation is
sample for sample the result of `synthesize` with the same parameters and seed (the tests assert it).

**Lifetimes.** `LinnetModel`, `Voice` and `LinnetSession` are classes that free their C handle in `deinit`. A
session keeps strong references to its model and voice, so the C API's "free sessions before the model" rule
is enforced by ARC; drop references in any order.

**Threads.** `LinnetModel` and `Voice` may be shared across threads and sessions: the model is immutable apart
from `threads`, and a voice changes only through `prepare(voice:)`, which replaces its state under a lock. A `LinnetSession` is single-threaded: drive it from one queue at a time; different sessions of the
same model may run concurrently. `threads` selects the worker count of the model's persistent pool (1 =
single-threaded, 0 = automatic, which is one thread on Apple platforms because it is tuned for the phones, where a second core does not pay off); `SynthParams.threads` applies it when a
session is created. The audio is bit-identical for every thread count. Change it between utterances, not while
a session steps. `LinnetPlayer.write` blocks while more than `bufferMillis` (default 8000 ms) of audio is queued,
which paces synthesis to real time when the queue is small; `stop()` may be called from any thread.

**Memory.** The fp16 weights file is 83 MB and stays resident (about 85 MB; roughly twice that transiently while loading);
a session adds about 20 MB of KV caches with the default `maxFrames` and guidance (half without guidance).
The static library adds about 2 MB to an arm64 app binary.

## Layout

```
bindings/ios/
  build-xcframework.sh     cargo build (ios, ios-sim arm64+x86_64, macos arm64) -> dist/LinnetTTS.xcframework (+ zip, checksum)
  device-smoke.sh          hosted tests + sample app on an attached iPhone (timings from the log)
  LinnetTTS/               Swift package: Package.swift, Sources/LinnetTTS (API + LinnetPlayer), Tests/LinnetTTSTests
  Sample/                  LinnetSample.xcodeproj: SwiftUI app (text, Speak, Stop, timings) + LinnetSampleTests host target
  dist/                    build output (ignored by git)
```

## Build

Prerequisites: Xcode 15+ (26.1 tested), Rust with `rustup target add aarch64-apple-ios aarch64-apple-ios-sim
x86_64-apple-ios aarch64-apple-darwin`.

```sh
bindings/ios/build-xcframework.sh            # --no-macos to drop the macOS slice
```

The script builds `runtime/linnet-tts` (staticlib, release profile: fat LTO, one codegen unit, NEON picked at
compile time, no `target-cpu`), lipo's the two simulator libraries, strips debug and local symbols, wraps the
C header with a `module.modulemap` (module `CLinnetTTS`) and runs `xcodebuild -create-xcframework`. Output:

```
dist/LinnetTTS.xcframework/{ios-arm64,ios-arm64_x86_64-simulator,macos-arm64}/liblinnet_tts.a
dist/LinnetTTS.xcframework.zip            + .sha256 and .checksum (swift package compute-checksum)
LinnetTTS/LinnetTTS.xcframework           copy for the package's local binary target
```

Slice sizes (stripped, 0.1.0 release build): ios-arm64 14.3 MB, simulator 28.5 MB (two architectures), macos-arm64 14.5 MB; zip
21 MB. Deployment targets: iOS 15, macOS 12 (`IPHONEOS_DEPLOYMENT_TARGET` / `MACOSX_DEPLOYMENT_TARGET`
override them). The macOS slice exists so that `swift build` / `swift test` work on an Apple-silicon host; it is
not a supported product.

## Integrate (SwiftPM)

Local: add `bindings/ios/LinnetTTS` as a package dependency (File > Add Package Dependencies > Add Local) or in a
`Package.swift`: `.package(path: "../LinnetTTS")` and `.product(name: "LinnetTTS", package: "LinnetTTS")`. The
sample does exactly this through `XCLocalSwiftPackageReference`.

Release: the root `Package.swift` points at `LinnetTTS-<version>.xcframework.zip` on the GitHub release `v<version>` with
its SwiftPM checksum; the archive is built by the `xcframework` Actions workflow (see `build/README.md`, "Release
checklist"). Consumers add `.package(url: "https://github.com/VoxRT/LinnetTTS.git", from: "0.4.0")` and the product
`LinnetTTS`.

Code signing: the xcframework holds static libraries, nothing to sign separately; the app's own signature covers
the linked code. Bitcode: not produced (Xcode 14+ does not use it). No equivalent of ProGuard exists on iOS; the
Swift API is kept intact by the linker and `linnet_*` symbols are referenced directly. Nothing but `libSystem`
and `AVFoundation` (for `LinnetPlayer`) is required at run time.

## Sample app

`Sample/LinnetSample.xcodeproj`: a text editor, Speak (streams `LinnetSession.step()` chunks into a `LinnetPlayer`
on a background queue, shows prime time, time to first chunk, mean and worst step and the synthesis RTF), Stop,
and a threads picker. It reads `linnet-en-35m.fp16.safetensors`, `tokenizer.model` and `voice.npy` from the app's
Documents directory; weights are not bundled. `UIFileSharingEnabled` and `LSSupportsOpeningDocumentsInPlace` are
on, so the folder is visible in Finder (device > Files tab, drag the files onto the app), in the Files app and
in Xcode (Window > Devices and Simulators > the app > Download/Replace Container).

Simulator (the model files are copied from `../../../local/`, relative to `bindings/ios/Sample`; `local/` = the unpacked weights release, see the root
README):

```sh
cd bindings/ios/Sample
xcodebuild -scheme LinnetSample -configuration Release -destination 'platform=iOS Simulator,name=iPhone 17 Pro' -derivedDataPath build build
xcrun simctl boot "iPhone 17 Pro"
xcrun simctl install booted build/Build/Products/Release-iphonesimulator/LinnetSample.app   # with -derivedDataPath build above
C=$(xcrun simctl get_app_container booted com.voxrt.linnet.sample data)
cp ../../../local/linnet-en-35m.fp16.safetensors ../../../local/tokenizer.model "$C/Documents/"
cp ../../../local/voices/linnet-en-f1.npy "$C/Documents/voice.npy"
xcrun simctl launch --console-pty booted com.voxrt.linnet.sample -autospeak "Hello there." -repeat 3
```

Launch arguments `-autospeak "<text>"`, `-threads N`, `-repeat N` make the app speak on start, log the timings
(`[linnet-sample] ...`) and exit, so it can be driven from `simctl` / `devicectl` without touching the screen.

Device: `LINNET_DEVICE=<udid> DEVELOPMENT_TEAM=<team> bindings/ios/device-smoke.sh` builds, installs, copies the
model files with `xcrun devicectl device copy to ... --domain-type appDataContainer` and launches the autospeak
runs. The team id is never committed: pass `DEVELOPMENT_TEAM` on the command line or put
`DEVELOPMENT_TEAM = <team>` into the untracked `bindings/ios/local.xcconfig` (included by `Sample/Config.xcconfig`).
Prerequisites for a device build from a script or an SSH session: the team's Apple ID signed into Xcode, and the login
keychain unlocked for that session (`security unlock-keychain ~/Library/Keychains/login.keychain-db`; otherwise codesign
fails with `errSecInternalComponent`). `xcodebuild -destination id=<udid>` takes the UDID that `xcodebuild -showdestinations`
prints, not the CoreDevice identifier of `devicectl list devices`; when launching with
`xcrun devicectl device process launch --device <id> --console com.voxrt.linnet.sample -- -autospeak "..."`, the `--`
separates the app's arguments from devicectl's own.

## Tests

`LinnetTTS/Tests/LinnetTTSTests`: version and typed errors (missing file -> `LinnetError.io`), constants and the
voice round trip, `synthesize` length == steps * 1920 and stream concatenation == `synthesize` bit for bit,
threads 1 / 4 / auto bit-exact, seed determinism, a timing report per thread count and a ten-utterance
sustained run with an MD5 of the audio (for cross-device comparison). The model files are looked up in
`$LINNET_ASSETS`, in the test bundle's `Assets/` folder, then in `<repo>/local/`; without them the model tests
are skipped.

The local package's binary target is `LinnetTTS/LinnetTTS.xcframework`, which is not in git: build it with
`bindings/ios/build-xcframework.sh` (needs Rust) or unzip the release asset `LinnetTTS-<version>.xcframework.zip` there.

```sh
cd bindings/ios/LinnetTTS
LINNET_ASSETS=$PWD/../../../local swift test -c release                                       # macOS host
TEST_RUNNER_LINNET_ASSETS=$PWD/../../../local xcodebuild test -scheme LinnetTTS \
    -destination 'platform=iOS Simulator,name=iPhone 17 Pro'                                  # simulator
```

A Swift package test bundle cannot run on a physical device by itself ("tool-hosted testing is unavailable on
device destinations"), so the same test file is also compiled into `LinnetSampleTests`, hosted by the sample
app, with `LinnetTTS/Tests/LinnetTTSTests/Assets/` copied in as a resource folder (`device-smoke.sh tests` does the copy
and the run; the files are ignored by git).

Results (measured on 0.0.1; unchanged in 0.1.0): all tests pass on the macOS host (Apple M5) and on the iPhone 17 Pro simulator, both as the
package tests and as `LinnetSampleTests`; the audio MD5 is identical on every Apple device and for every thread count
(it differs from the x86-64 reference MD5 of the weights release: the platforms' math libraries differ below 2e-3). Host
timings (release, 66-step sentence; RTF in this section = prime pass plus all steps over the audio duration, as the test
prints it, while the root README tables use step / 80 ms): threads 1 mean 3.3 ms per step (RTF 5 %), threads 2 mean 1.9 ms,
threads 4 mean 2.7 ms (two threads pay off on an M5; `auto` still resolves to one thread because it is tuned for the phones). The simulator runs on the same host CPU and gives
the same numbers in a Release test host; it does not predict a phone. Device runs: `device-smoke.sh` (needs an
unlocked login keychain on the Mac for `codesign`).

Device results (measured on 0.0.1, unchanged in 0.1.0, with the voice part of the prefix recomputed in every prime; since 0.2
`loadVoice` prepares the voice and the test's prime is text-only, see "Playback timing" below; iPhone 13 Pro Max, A15, iOS 27, hosted `LinnetSampleTests`, release): all 6 tests pass; the audio
MD5s equal the macOS host and simulator values for every thread count (same NEON kernels, thread-count independent
result). Timings on the 68-step sentence (5.44 s of audio): threads 1 — prime 79 ms, first chunk 85 ms, mean step
5.50 ms (worst 6.0), RTF 8.3 %; threads 2 (`auto` resolved to the two performance cores when this was measured; it is
one thread now) — prime 46 ms, first chunk 51 ms, mean step 4.57 ms (worst 7.2), RTF 6.6 %; threads 4 — mean step
17.2 ms (worst 97 ms), RTF 23 %: oversubscribing onto the efficiency cores hurts badly, which is why `auto` never exceeds
the performance-core count. Ten utterances back to back
with `auto`: 333 steps, 26.6 s of audio in 3.9 s (RTF 14.6 %, includes ten primes and sustained-load scheduling).
Recommended default on iOS: `threads = 0`, which the runtime resolves to one thread on Apple platforms (see below).

Step time under real-time pacing: when the sample paces synthesis to playback (`-bufferms 400`: the player blocks
once 400 ms of audio is queued), the CPU idles about 75 ms of every 80 ms step and iOS lowers the core clock and moves the
short bursts to efficiency cores; the same A15 then shows 23 ms per step instead of 5.5 ms. This is power
management, not runtime cost: `-noaudio` or `-nopace` (synthesis never blocks on the player) restores 5.4 ms
with the audio engine running and the UI updating. Measure throughput without pacing; for the tightest
real-time margin on slow phones, synthesize in bursts with a large queue (`LinnetPlayer(bufferMillis:)`; the default
of 8 s, also the sample's default, does this) so the core runs at full clock and then sleeps. `device-pace-experiment.sh` runs these modes on a device.

**Playback timing (0.2).** `LinnetPlayer.timing` records when the first buffer went through the output: when it was
scheduled, the onset of its first sample at the device (the player node's render clock plus
`AVAudioSession.outputLatency`, and, as a cross-check, the first `.dataPlayedBack` callback minus the buffer's
duration) and that callback itself, i.e. when the first buffer had fully played back (Apple accounts for the device
latency in it; it marks the *end* of the first 50 ms chunk, not the onset). `prewarm()` starts the engine and plays
50 ms of silence before the first chunk; otherwise the first `write` starts the engine. The sample takes `-prewarm`.
iPhone 13 Pro Max (A15), 44-character sentence, one thread, prepared voice, six runs each: engine started by the
first chunk — prime 29 ms, first chunk 38 ms, scheduled at 82–83 ms (`engine.start()` + `play()` take about 45 ms),
first sample at the speaker 182–183 ms (190–193 ms by subtraction), first buffer fully played back 240–243 ms (the
first utterance after launch: 112 / 212 / 267 ms); engine prewarmed — prime 29–32 ms, first chunk 39–42 ms, scheduled
at once, first sample 148 ms by both methods, fully played back 197–202 ms. The 105–110 ms between scheduling and the
sound is the audio engine's and the device's output latency, not a buffer of the player: playback starts on the first
buffer. iPhone 11 (A13), same protocol (Low Power Mode off; with it on every compute figure doubles): engine started by
the first chunk — first chunk 41–45 ms, scheduled at 79–84 ms, first sample 176–182 ms, fully played back 230–241 ms
(first utterance after a process launch: 28 / 130 / 227 / 288 ms); engine prewarmed — first chunk 38–40 ms, first sample
145–147 ms, fully played back 192–200 ms. Without the audio engine (`-noaudio`) the A13 primes the same sentence in
16–17 ms and returns the first chunk at 23–27 ms; with the engine running, the 2.5 s of idle playback between utterances
lets the core clock down, and the next prime takes about 30 ms. A process launch with the files in the OS cache loads the
model in 135–223 ms (weights 53–143 ms, voice 80–82 ms), so tap-to-first-sound from a cold process is about 0.4–0.5 s on
the A13.

Baseline device (iPhone 11, A13, iOS 26, sample app, 80-step sentence): threads 1 — prime 97–106 ms, first chunk
107–116 ms, mean step 7.1 ms (worst 9.6) without pacing (re-measured on 0.1.0: prime 99–113 ms, first chunk 109–122 ms, mean
step 6.4–7.1 ms, worst up to 11.9 ms); threads 2 — prime 78 ms, first chunk 88 ms, but mean step 14 ms (worst 30 ms): the second
thread helps the prime and hurts the step, which is why `auto` is one thread; under real-time pacing both show ≈ 22 ms
per step for the power-management reason described above. The A13 is the oldest device measured (the package
targets iOS 15, which runs on older chips) and leaves a ten-fold margin against the 80 ms step budget. Hosted XCTests on the A13: 6/6, audio MD5s identical to the A15 and
the Mac; threads 1 — 6.7 ms per step, threads 2 — 11.4 ms (worst 31), threads 4 — 47 ms: the pool hurts the step on
Apple silicon, so `threads = 0` now means one thread there (the prime pass is the only part that gains from a second
core, 97 → 68 ms).

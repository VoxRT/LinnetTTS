# Security policy

## Scope

The LinnetTTS runtime loads model weights (safetensors), a SentencePiece tokenizer and voice files (`.npy`) from disk and exposes
a C API (`runtime/linnet-tts/include/linnet_tts.h`) used by the iOS and Linux bindings; the Android (JNI) and Python (pyo3) bindings link the Rust
crate directly. Parsing of these inputs, memory safety in the runtime and the
bindings, and the build and packaging scripts in this repository are in scope. So is anything that lets a crafted weight, voice
or tokenizer file do more than fail to load.

Out of scope here: the quality or behavior of the speech itself, misuse of voice cloning (covered by the Studio terms), VoxRT
Studio and voxrt.com (report those to the same address below, marked as a Studio report), and vulnerabilities in third-party
dependencies that we only consume (report them upstream; a note to us is still welcome so we can update).

## Supported versions

Fixes go into the latest `vX.Y.Z` release line (see Releases); older releases are not patched. Weights releases (`weights-vN`)
contain data files only (safetensors, SentencePiece model, `.npy`, plus license, notice, model card and checksums); a parsing problem in those files is a runtime bug and is
fixed in the runtime.

## Reporting a vulnerability

Please do not open a public issue or discussion. Use one of these:

- GitHub private vulnerability reporting: "Security" tab of the repository, then "Report a vulnerability".
- Email: <security@voxrt.com>. If you need to encrypt, ask for a key in a first plain message.

Include the version or commit, the platform, what the issue allows, and a reproduction (a crafted file is fine as an
attachment or a script that generates it). We acknowledge reports within five business days and keep you informed while we
work on a fix. We ask for coordinated disclosure: give us up to 90 days before publishing details, less if the fix ships
sooner. We credit reporters in the release notes unless they prefer otherwise.

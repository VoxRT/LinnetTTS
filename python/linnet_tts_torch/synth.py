"""`Linnet`: text + voice latents -> 24 kHz speech (offline and streaming)."""

from __future__ import annotations

import hashlib
import math
import string

import dataclasses
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .decoder import SAMPLE_RATE, DecoderConfig, VocosDecoder
from .lm import FlowLM, LMConfig
from .textnorm import Normalizer
from .tokenizer import Tokenizer

WEIGHTS_FORMAT = "linnet-tts/1"
# Language assumed for weight files that do not declare `lang` (the v1 and v2 releases).
DEFAULT_TEXT_LANGUAGE = "en"
# Characters a `lang` tag may contain; the same rule as the Rust runtime's `config::text_language`.
_LANG_TAG_CHARS = frozenset(string.ascii_letters + string.digits + "-_")
# The codec decoder was trained to reproduce its input delayed by this many samples; the synthesis
# output is advanced by the same amount (first `OUTPUT_DELAY` samples dropped, zeros appended) so
# that it lines up with the latent grid.
OUTPUT_DELAY = 720


def _lm_frames_to_codec(latents: torch.Tensor) -> torch.Tensor:
    """[B, S, 48] LM steps -> [B, 2S, 24] codec frames (first half = even frame, second half = odd)."""
    b, s, d = latents.shape
    return latents.reshape(b, s * 2, d // 2)


def text_language_from_metadata(meta: Mapping[str, str]) -> str:
    """The `lang` key of the weights metadata, trimmed: `DEFAULT_TEXT_LANGUAGE` when the key is absent;
    `ValueError` when it is present but blank or not a plausible language tag (ASCII letters, digits,
    `-` and `_`), the same rule and failure as the Rust runtime (`config::text_language`,
    `Error::Format`)."""
    raw = meta.get("lang")
    if raw is None:
        return DEFAULT_TEXT_LANGUAGE
    tag = str(raw).strip()
    if not tag:
        raise ValueError("weights metadata: lang is blank")
    if any(c not in _LANG_TAG_CHARS for c in tag):
        raise ValueError(f"weights metadata: lang {raw!r} is not a language tag")
    return tag


def prepare_text(text: str, normalizer: Normalizer | None, normalize: bool = True,
                 allow_digits_passthrough: bool = False) -> str:
    """The text the model tokenizes for `text`: `text` itself with `normalize=False` (or without a
    normalizer for the model's language), otherwise the normalizer's output. The single funnel
    of `Linnet.generate`, `Linnet.stream` and `Linnet.normalize_text`; the same rule as the Rust
    runtime's `Linnet::normalize_text`."""
    if not normalize or normalizer is None:
        return text
    return normalizer.normalize(text, allow_digits_passthrough=allow_digits_passthrough)


class Linnet:
    def __init__(self, lm: FlowLM, decoder: VocosDecoder, tokenizer: Tokenizer,
                 default_cfg: float = 2.0, default_eos_threshold: float = -1.0,
                 lang: str = DEFAULT_TEXT_LANGUAGE, tokenizer_sha256: str | None = None):
        self.lm = lm.eval()
        self.decoder = decoder.eval()
        self.tokenizer = tokenizer
        self.sample_rate = SAMPLE_RATE
        # Sampling defaults the weight file declares (`default_cfg`, `default_eos_threshold`);
        # 2.0 / -1.0 for weight files without the keys (the v1 release).
        self.default_cfg = float(default_cfg)
        self.default_eos_threshold = float(default_eos_threshold)
        if not (math.isfinite(self.default_cfg) and self.default_cfg > 0):
            raise ValueError(f"default_cfg {default_cfg!r} must be finite and > 0")
        if not math.isfinite(self.default_eos_threshold):
            raise ValueError(f"default_eos_threshold {default_eos_threshold!r} must be finite")
        # SHA-256 the weight file declares for its tokenizer (`tokenizer_sha256`), if any.
        self.tokenizer_sha256 = tokenizer_sha256
        # Text language (`lang` in the metadata) and its normalizer. A language this package has
        # no rules for keeps the tag and passes text through unnormalized (`normalizer is None`).
        self.language = str(lang).strip()
        try:
            self.normalizer: Normalizer | None = Normalizer(self.language)
        except ValueError:
            self.normalizer = None

    # ------------------------------------------------------------------ weights
    @staticmethod
    def build_from_config(lm_cfg: LMConfig, dec_cfg: DecoderConfig) -> tuple[FlowLM, VocosDecoder]:
        return FlowLM(lm_cfg), VocosDecoder(dec_cfg)

    @classmethod
    def from_files(cls, weights: str | Path, tokenizer: str | Path, device: str | torch.device = "cpu") -> "Linnet":
        from safetensors import safe_open

        with safe_open(str(weights), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        if meta.get("format") != WEIGHTS_FORMAT:
            raise ValueError(f"unexpected weights format {meta.get('format')!r}, want {WEIGHTS_FORMAT!r}")
        lang = text_language_from_metadata(meta)
        tokenizer_sha256 = meta.get("tokenizer_sha256")
        if tokenizer_sha256 is not None:
            tokenizer_sha256 = tokenizer_sha256.strip().lower()
            if len(tokenizer_sha256) != 64 or any(c not in "0123456789abcdef" for c in tokenizer_sha256):
                raise ValueError(f"weights metadata: tokenizer_sha256 {meta['tokenizer_sha256']!r} is not a 64-digit hex string")
            actual = hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest()
            if actual != tokenizer_sha256:
                raise ValueError(
                    f"tokenizer {tokenizer} (sha256 {actual}) is not the one the weights were trained with "
                    f"(sha256 {tokenizer_sha256})"
                )
        lm_cfg = LMConfig(**json.loads(meta["lm_config"]))
        dec_cfg = DecoderConfig(**json.loads(meta["decoder_config"]))
        lm, dec = cls.build_from_config(lm_cfg, dec_cfg)
        tensors = load_file(str(weights), device="cpu")
        lm_sd = {k[len("lm."):]: v for k, v in tensors.items() if k.startswith("lm.")}
        dec_sd = {k[len("decoder."):]: v for k, v in tensors.items() if k.startswith("decoder.")}
        lm.load_state_dict(lm_sd, strict=True)
        dec.load_state_dict(dec_sd, strict=True)
        lm.to(device)
        dec.to(device)
        return cls(lm, dec, Tokenizer(tokenizer, expected_vocab=lm_cfg.vocab_size),
                   default_cfg=float(meta.get("default_cfg", 2.0)),
                   default_eos_threshold=float(meta.get("default_eos_threshold", -1.0)),
                   lang=lang, tokenizer_sha256=tokenizer_sha256)

    @staticmethod
    def save_weights(path: str | Path, lm: FlowLM, decoder: VocosDecoder, extra_meta: dict | None = None):
        tensors = {f"lm.{k}": v.detach().cpu().contiguous() for k, v in lm.state_dict().items()}
        tensors.update({f"decoder.{k}": v.detach().cpu().contiguous() for k, v in decoder.state_dict().items()})
        meta = {
            "format": WEIGHTS_FORMAT,
            "lm_config": json.dumps(dataclasses.asdict(lm.cfg)),
            "decoder_config": json.dumps(dataclasses.asdict(decoder.cfg)),
            "sample_rate": str(SAMPLE_RATE),
            "output_delay": str(OUTPUT_DELAY),
        }
        if extra_meta:
            meta.update({k: str(v) for k, v in extra_meta.items()})
        save_file(tensors, str(path), metadata=meta)

    @staticmethod
    def load_voice(path: str | Path) -> torch.Tensor:
        """Voice-prompt latents [Tv, 48] from a .npy file; the voice files are distributed with the weights release
        (this package does not compute them)."""
        arr = np.load(str(path))
        if arr.ndim != 2 or arr.shape[1] != 48:
            raise ValueError(f"voice latents must be [T, 48], got {arr.shape}")
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    # ------------------------------------------------------------------ text
    def set_language(self, lang: str) -> None:
        """Normalize text for `lang` from now on (BCP-47; the primary subtag picks the rules, so
        `"en-US"` and `"en"` are the same). An unknown language raises `ValueError` and changes
        nothing, so synthesis itself never fails on the language."""
        normalizer = Normalizer(str(lang).strip())  # ValueError for an unknown language
        self.language = str(lang).strip()
        self.normalizer = normalizer

    def normalize_text(self, text: str, normalize: bool = True, allow_digits_passthrough: bool = False) -> str:
        """The text `generate` / `stream` tokenize for `text` with these flags: numbers, dates,
        money, units and the like spelled out in `language`; with `normalize=False` the text
        itself. Pass the result back with `normalize=False` to say exactly that."""
        return prepare_text(text, self.normalizer, normalize, allow_digits_passthrough)

    def _prepare_text(self, text: str, normalize: bool, allow_digits_passthrough: bool) -> str:
        """`normalize_text` after the blank check of `_resolve`: the one place the text entry points
        go through before `tokenizer.encode_tensor`."""
        return prepare_text(text, self.normalizer, normalize, allow_digits_passthrough)

    # ------------------------------------------------------------------ inference
    @property
    def device(self) -> torch.device:
        return self.lm.device

    def _voice(self, voice_latents) -> torch.Tensor:
        v = torch.as_tensor(np.asarray(voice_latents) if not torch.is_tensor(voice_latents) else voice_latents)
        ld = self.lm.cfg.latent_dim
        if v.ndim != 2 or v.shape[1] != ld or v.shape[0] == 0:
            raise ValueError(f"voice latents must be [T, {ld}] with T >= 1, got {tuple(v.shape)}")
        return v.to(self.device, torch.float32)

    def _resolve(self, text: str, temp: float, cfg: float | None, max_frames: int,
                 eos_threshold: float | None) -> tuple[float, float]:
        """The same argument rules as the Rust runtime and the `linnet-tts` wheel; `None` for
        `cfg` / `eos_threshold` takes the defaults the weight file declares."""
        if not text or not text.strip():
            raise ValueError("empty input: the text is blank")
        if not (temp >= 0.0 and math.isfinite(temp)):
            raise ValueError(f"temp {temp} must be finite and >= 0")
        cfg = self.default_cfg if cfg is None else cfg
        eos_threshold = self.default_eos_threshold if eos_threshold is None else eos_threshold
        if not math.isfinite(cfg):
            raise ValueError("cfg must be finite")
        if not math.isfinite(eos_threshold):
            raise ValueError("eos_threshold must be finite")
        if max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        return cfg, eos_threshold

    @torch.no_grad()
    def generate(
        self,
        text: str,
        voice_latents,
        temp: float = 0.3,
        cfg: float | None = None,
        max_frames: int = 300,
        eos_threshold: float | None = None,
        generator: torch.Generator | None = None,
        normalize: bool = True,
        allow_digits_passthrough: bool = False,
    ) -> torch.Tensor:
        """Sample LM latents for `text` -> [T, 48] in codec space (T <= max_frames).

        `cfg` / `eos_threshold` default to the values the weight file declares
        (`default_cfg`, `default_eos_threshold`). `normalize` runs the text normalizer first
        (`normalize_text`); `allow_digits_passthrough` leaves digit runs the rules did not cover
        as digits instead of reading them one by one."""
        cfg, eos_threshold = self._resolve(text, temp, cfg, max_frames, eos_threshold)
        tokens = self.tokenizer.encode_tensor(self._prepare_text(text, normalize, allow_digits_passthrough))
        frames = list(
            self.lm.generate(
                tokens, self._voice(voice_latents), temp=temp, cfg=cfg, max_frames=max_frames,
                eos_threshold=eos_threshold, generator=generator,
            )
        )
        if not frames:
            return torch.zeros(0, self.lm.cfg.latent_dim, device=self.device)
        return torch.stack(frames, dim=0)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[T, 48] LM latents -> waveform [T * 1920] float32 at 24 kHz (output delay compensated)."""
        if latents.shape[0] == 0:
            return torch.zeros(0, device=self.device)
        z = _lm_frames_to_codec(latents.to(self.device, torch.float32)[None])
        wav = self.decoder(z)[:, 0]  # [1, 2T * 960]
        wav = F.pad(wav[:, OUTPUT_DELAY:], (0, OUTPUT_DELAY))
        return wav[0]

    @torch.no_grad()
    def synthesize(self, text: str, voice_latents, **kw) -> torch.Tensor:
        return self.decode(self.generate(text, voice_latents, **kw))

    @torch.no_grad()
    def stream(
        self,
        text: str,
        voice_latents,
        temp: float = 0.3,
        cfg: float | None = None,
        max_frames: int = 300,
        eos_threshold: float | None = None,
        generator: torch.Generator | None = None,
        pad_tail: bool = True,
        normalize: bool = True,
        allow_digits_passthrough: bool = False,
    ) -> Iterator[torch.Tensor]:
        """Yield audio chunks (float32, 24 kHz) as the LM produces each step.

        Concatenating the chunks gives exactly `decode(generate(...))` when `pad_tail` is set:
        the first chunk is shorter by `OUTPUT_DELAY` samples and the final chunk is the delay's
        worth of zeros. `cfg` / `eos_threshold` default to the weight file's values;
        `normalize` / `allow_digits_passthrough` as in `generate`.
        """
        cfg, eos_threshold = self._resolve(text, temp, cfg, max_frames, eos_threshold)
        tokens = self.tokenizer.encode_tensor(self._prepare_text(text, normalize, allow_digits_passthrough))
        st = self.decoder.init_stream(1, self.device)
        skip = OUTPUT_DELAY
        n_steps = 0
        for lat in self.lm.generate(
            tokens, self._voice(voice_latents), temp=temp, cfg=cfg, max_frames=max_frames,
            eos_threshold=eos_threshold, generator=generator,
        ):
            n_steps += 1
            z = _lm_frames_to_codec(lat.view(1, 1, -1))  # [1, 2, 24]
            pieces = [self.decoder.stream_step(z[:, i : i + 1], st)[0] for i in range(z.shape[1])]
            chunk = torch.cat(pieces)
            if skip:
                cut = min(skip, chunk.shape[0])
                chunk = chunk[cut:]
                skip -= cut
            if chunk.shape[0]:
                yield chunk
        if pad_tail and n_steps:
            yield torch.zeros(OUTPUT_DELAY, device=self.device)

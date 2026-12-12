"""Kyutai Pocket TTS engine with streaming CPU synthesis and consented local voice cloning."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from voice_platform.audio.dsp import (
    apply_fade,
    float32_to_pcm16_bytes,
    peak_normalize,
    resample_audio,
)
from voice_platform.config import PocketTtsConfig
from voice_platform.core.types import TtsChunk, VoiceProfile
from voice_platform.tts.base import TTSEngine
from voice_platform.tts.text_normalizer import clean_text_for_speech

logger = logging.getLogger(__name__)


class PocketTtsEngine(TTSEngine):
    """MIT-licensed Kyutai Pocket TTS (~100M) for ultra-natural English + zero-shot cloning."""

    name = "pocket_tts"

    def __init__(self, cfg: PocketTtsConfig) -> None:
        self.cfg = cfg
        self._model = None
        self._lock = threading.Lock()
        self._voice_states: dict[str, Any] = {}
        self._load_error: str | None = None

    def ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from pocket_tts import TTSModel

            t0 = time.perf_counter()
            import huggingface_hub.constants as hf_const

            prev_offline = hf_const.HF_HUB_OFFLINE
            try:
                # Prefer local cache first so offline runs never hang on DNS retries.
                hf_const.HF_HUB_OFFLINE = True
                self._model = TTSModel.load_model(
                    language=self.cfg.language,
                    sampler_decode_steps=self.cfg.sampler_decode_steps,
                    quantize=self.cfg.quantize,
                )
            except Exception as offline_exc:
                hf_const.HF_HUB_OFFLINE = prev_offline
                try:
                    self._model = TTSModel.load_model(
                        language=self.cfg.language,
                        sampler_decode_steps=self.cfg.sampler_decode_steps,
                        quantize=self.cfg.quantize,
                    )
                except Exception as exc:
                    self._load_error = str(exc) or str(offline_exc)
                    logger.warning("Pocket TTS quantized load failed (%s); retrying unquantized.", exc)
                    self._model = TTSModel.load_model(
                        language=self.cfg.language,
                        sampler_decode_steps=self.cfg.sampler_decode_steps,
                        quantize=False,
                    )
            finally:
                hf_const.HF_HUB_OFFLINE = prev_offline
            logger.info(
                "Loaded Pocket TTS (quantize=%s, cloning=%s) in %.2fs",
                self.cfg.quantize,
                getattr(self._model, "has_voice_cloning", False),
                time.perf_counter() - t0,
            )
            return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_voice_state(self, voice: VoiceProfile):
        model = self.ensure_loaded()
        if voice.id in self._voice_states:
            return self._voice_states[voice.id]

        if voice.reference_audio_path:
            ref = Path(voice.reference_audio_path)
            if not ref.exists():
                raise FileNotFoundError(f"Cloned voice reference file missing: {ref}")
            if self.cfg.require_consent_for_cloning and not voice.consent_confirmed:
                raise PermissionError(f"Voice '{voice.id}' lacks explicit consent attestation.")
            if not getattr(model, "has_voice_cloning", False):
                raise PermissionError(
                    "Pocket TTS voice cloning requires HuggingFace access to kyutai/pocket-tts "
                    "(run `hf auth login` after accepting model terms)."
                )
            state = model.get_state_for_audio_prompt(str(ref))
        else:
            import huggingface_hub.constants as hf_const

            preset = voice.pocket_voice or "alba"
            prev_offline = hf_const.HF_HUB_OFFLINE
            try:
                hf_const.HF_HUB_OFFLINE = True
                state = model.get_state_for_audio_prompt(preset)
            except Exception:
                hf_const.HF_HUB_OFFLINE = prev_offline
                state = model.get_state_for_audio_prompt(preset)
            finally:
                hf_const.HF_HUB_OFFLINE = prev_offline

        self._voice_states[voice.id] = state
        return state

    def invalidate_voice_cache(self, voice_id: str) -> None:
        self._voice_states.pop(voice_id, None)

    def synthesize_stream(
        self,
        text: str,
        voice: VoiceProfile,
        language: str = "auto",
        speed: float = 1.0,
    ) -> Iterator[TtsChunk]:
        cleaned = clean_text_for_speech(text)
        if not cleaned:
            return

        model = self.ensure_loaded()
        voice_state = self._get_voice_state(voice)
        sr = int(getattr(model, "sample_rate", 24000))

        t0 = time.perf_counter()
        for idx, chunk_tensor in enumerate(model.generate_audio_stream(voice_state, cleaned)):
            audio = chunk_tensor.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
            if sr != 24000:
                audio = resample_audio(audio, sr, 24000)
                out_sr = 24000
            else:
                out_sr = sr
            audio = apply_fade(peak_normalize(audio, target_peak=0.90), out_sr, fade_ms=4.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            yield TtsChunk(
                audio_pcm16=float32_to_pcm16_bytes(audio),
                sample_rate=out_sr,
                text_segment=cleaned if idx == 0 else "",
                segment_language="en",
                engine=self.name,
                chunk_index=idx,
                synthesis_ms=round(elapsed_ms, 2),
            )
            t0 = time.perf_counter()

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "license": "MIT",
            "enabled": self.cfg.enabled,
            "loaded": self.is_loaded,
            "voice_cloning_available": getattr(self._model, "has_voice_cloning", None),
            "load_error": self._load_error,
        }

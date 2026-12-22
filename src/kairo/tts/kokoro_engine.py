"""Kokoro-82M ONNX TTS engine with bilingual Hinglish routing and style-vector blending."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from kairo.audio.dsp import (
    apply_fade,
    float32_to_pcm16_bytes,
    peak_normalize,
    resample_audio,
)
from kairo.config import KokoroTtsConfig
from kairo.core.types import TtsChunk, VoiceProfile
from kairo.tts.base import TTSEngine
from kairo.tts.text_normalizer import segment_bilingual_text

logger = logging.getLogger(__name__)

def _resolve_lang_code(voice: VoiceProfile, seg_lang: str, default_en_voice: str) -> str:
    if seg_lang == "hi":
        return "hi"
    # Use British phonemizer for bf_*/bm_* voices (e.g., Emma, Alice, George) for natural prosody & accent.
    en_voice = voice.kokoro_en_voice or default_en_voice
    if en_voice.startswith(("bf_", "bm_")) or voice.id.startswith("en_british_"):
        return "en-gb"
    return "en-us"


class KokoroTtsEngine(TTSEngine):
    """Apache-2.0 Kokoro-82M ONNX synthesis engine for English, Hindi & Hinglish."""

    name = "kokoro"

    def __init__(self, cfg: KokoroTtsConfig, model_path: Path, voices_path: Path) -> None:
        self.cfg = cfg
        self.model_path = model_path
        self.voices_path = voices_path
        self._kokoro = None
        self._blended_cache: dict[str, np.ndarray] = {}

    def ensure_loaded(self):
        if self._kokoro is not None:
            return self._kokoro
        if not self.model_path.exists() or not self.voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro model files not found: {self.model_path}, {self.voices_path}. "
                "Run scripts/download_models.py first."
            )
        from kokoro_onnx import Kokoro

        t0 = time.perf_counter()
        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        logger.info("Loaded Kokoro-82M ONNX in %.2fs", time.perf_counter() - t0)
        return self._kokoro

    @property
    def is_loaded(self) -> bool:
        return self._kokoro is not None

    def available_base_voices(self) -> list[str]:
        kokoro = self.ensure_loaded()
        return sorted(kokoro.get_voices())

    def _resolve_style(self, voice: VoiceProfile, seg_lang: str) -> Any:
        kokoro = self.ensure_loaded()
        if voice.kokoro_blend:
            cache_key = voice.id
            if cache_key not in self._blended_cache:
                blended = None
                total_w = 0.0
                for base_name, weight in voice.kokoro_blend.items():
                    style = kokoro.get_voice_style(base_name)
                    w = float(weight)
                    blended = style * w if blended is None else blended + (style * w)
                    total_w += w
                if blended is None or total_w <= 0.0:
                    raise ValueError(f"Invalid kokoro_blend for voice '{voice.id}'")
                self._blended_cache[cache_key] = (blended / total_w).astype(np.float32)
            return self._blended_cache[cache_key]

        if seg_lang == "hi":
            return voice.kokoro_hi_voice or self.cfg.default_hi_voice
        return voice.kokoro_en_voice or self.cfg.default_en_voice

    def synthesize_stream(
        self,
        text: str,
        voice: VoiceProfile,
        language: str = "auto",
        speed: float = 1.0,
    ) -> Iterator[TtsChunk]:
        kokoro = self.ensure_loaded()
        segments = segment_bilingual_text(text, preferred_language=language)
        if not segments:
            return

        eff_speed = speed * voice.default_speed if speed != 1.0 else voice.default_speed
        for idx, seg in enumerate(segments):
            t0 = time.perf_counter()
            lang_code = _resolve_lang_code(voice, seg.lang, self.cfg.default_en_voice)
            style = self._resolve_style(voice, seg.lang)
            samples, sr = kokoro.create(
                seg.text,
                voice=style,
                speed=eff_speed,
                lang=lang_code,
                sentence_pause=0.22,
                clause_pause=0.09,
            )
            audio = np.asarray(samples, dtype=np.float32)
            if sr != 24000:
                audio = resample_audio(audio, sr, 24000)
                sr = 24000
            audio = apply_fade(peak_normalize(audio, target_peak=0.88), sr, fade_ms=10.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            yield TtsChunk(
                audio_pcm16=float32_to_pcm16_bytes(audio),
                sample_rate=sr,
                text_segment=seg.text,
                segment_language=seg.lang,
                engine=self.name,
                chunk_index=idx,
                synthesis_ms=round(elapsed_ms, 2),
            )

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "license": "Apache-2.0",
            "downloaded": self.model_path.exists() and self.voices_path.exists(),
            "loaded": self.is_loaded,
            "model_path": str(self.model_path),
        }

"""Faster-Whisper (CTranslate2 INT8) STT engine optimized for Intel CPU & Hinglish."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from voice_platform.config import SttProfileConfig
from voice_platform.core.types import TranscriptionResult, TranscriptSegment
from voice_platform.stt.base import STTEngine

logger = logging.getLogger(__name__)


class FasterWhisperEngine(STTEngine):
    """CTranslate2-accelerated Whisper engine for CPU execution."""

    def __init__(
        self,
        profile_name: str,
        profile_cfg: SttProfileConfig,
        model_path: Path,
        cpu_threads: int = 6,
    ) -> None:
        self.name = profile_name
        self.profile_cfg = profile_cfg
        self.model_path = model_path
        self.cpu_threads = cpu_threads
        self._model: WhisperModel | None = None
        self._load_error: str | None = None

    def ensure_loaded(self) -> WhisperModel:
        if self._model is not None:
            return self._model

        target = str(self.model_path) if (self.model_path / "model.bin").exists() else self.profile_cfg.model_id
        logger.info(
            "Loading STT model '%s' from %s (compute=%s, threads=%d)",
            self.name,
            target,
            self.profile_cfg.compute_type,
            self.cpu_threads,
        )
        t0 = time.perf_counter()
        self._model = WhisperModel(
            target,
            device="cpu",
            compute_type=self.profile_cfg.compute_type,
            cpu_threads=self.cpu_threads,
            num_workers=1,
        )
        logger.info("Loaded STT '%s' in %.2fs", self.name, time.perf_counter() - t0)
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        prompt: str | None = None,
        beam_size: int = 3,
    ) -> TranscriptionResult:
        if audio_16k.size < 1600:
            return TranscriptionResult(
                text="",
                language=language or "en",
                language_probability=1.0,
                duration_s=audio_16k.size / 16000.0,
                inference_ms=0.0,
                rtf=0.0,
                profile=self.name,
            )

        model = self.ensure_loaded()
        duration_s = float(audio_16k.size) / 16000.0
        eff_language = language
        if eff_language in ("auto", "hinglish", ""):
            eff_language = self.profile_cfg.default_language
        eff_prompt = prompt if prompt is not None else (self.profile_cfg.initial_prompt or None)

        t0 = time.perf_counter()
        segments_iter, info = model.transcribe(
            audio_16k.astype(np.float32, copy=False),
            language=eff_language,
            beam_size=beam_size,
            best_of=1 if beam_size == 1 else 3,
            initial_prompt=eff_prompt,
            condition_on_previous_text=False,
            vad_filter=False,
            temperature=0.0,
        )
        segments_out: list[TranscriptSegment] = []
        texts: list[str] = []
        for seg in segments_iter:
            txt = seg.text.strip()
            if txt:
                texts.append(txt)
                segments_out.append(
                    TranscriptSegment(
                        start_s=round(float(seg.start), 3),
                        end_s=round(float(seg.end), 3),
                        text=txt,
                        avg_logprob=round(float(seg.avg_logprob), 3),
                        no_speech_prob=round(float(seg.no_speech_prob), 3),
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / max(duration_s, 1e-4)
        return TranscriptionResult(
            text=" ".join(texts).strip(),
            language=getattr(info, "language", eff_language or "en") or "en",
            language_probability=round(float(getattr(info, "language_probability", 1.0)), 3),
            duration_s=round(duration_s, 3),
            inference_ms=round(elapsed_ms, 2),
            rtf=round(rtf, 4),
            profile=self.name,
            segments=segments_out,
        )

    def info(self) -> dict[str, Any]:
        return {
            "profile": self.name,
            "engine": self.profile_cfg.engine,
            "model_id": self.profile_cfg.model_id,
            "local_dir": str(self.model_path),
            "downloaded": (self.model_path / "model.bin").exists(),
            "loaded": self.is_loaded,
            "compute_type": self.profile_cfg.compute_type,
        }

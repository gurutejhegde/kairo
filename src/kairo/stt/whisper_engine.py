"""Faster-Whisper (CTranslate2 INT8) STT engine optimized for Intel CPU & Hinglish."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from kairo.config import SttConfig, SttProfileConfig
from kairo.core.types import TranscriptionResult, TranscriptSegment, TranscriptWord
from kairo.stt.base import STTEngine
from kairo.stt.refiner import assess_uncertainty_and_refine

logger = logging.getLogger(__name__)


class FasterWhisperEngine(STTEngine):
    """CTranslate2-accelerated Whisper engine for CPU execution."""

    def __init__(
        self,
        profile_name: str,
        profile_cfg: SttProfileConfig,
        model_path: Path,
        cpu_threads: int = 4,
        stt_cfg: SttConfig | None = None,
    ) -> None:
        self.name = profile_name
        self.profile_cfg = profile_cfg
        self.model_path = model_path
        self.cpu_threads = cpu_threads
        self.stt_cfg = stt_cfg or SttConfig()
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
        word_timestamps: bool | None = None,
        hotwords: list[str] | None = None,
        refine: bool = True,
        temperature: float | tuple[float, ...] | None = None,
        pad_end_ms: int | None = None,
    ) -> TranscriptionResult:
        if audio_16k.size < 1600:
            return TranscriptionResult(
                text="",
                raw_text="",
                refined_text="",
                language=language or self.profile_cfg.default_language or "en",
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

        eff_word_ts = self.stt_cfg.word_timestamps if word_timestamps is None else word_timestamps
        eff_pad_end_ms = self.stt_cfg.pad_end_ms if pad_end_ms is None else pad_end_ms
        eff_beam = beam_size
        if eff_beam > 1 and self.profile_cfg.beam_size_final is not None:
            eff_beam = self.profile_cfg.beam_size_final

        if temperature is not None:
            eff_temp: float | list[float] = list(temperature) if isinstance(temperature, tuple) else temperature
        elif eff_beam == 1:
            # Fast partials stay greedy at temperature 0.0
            eff_temp = 0.0
        else:
            eff_temp = self.profile_cfg.temperature_fallback or self.stt_cfg.temperature_fallback

        merged_hotwords: list[str] = list(self.stt_cfg.hotwords)
        merged_hotwords.extend(self.profile_cfg.hotwords)
        if hotwords:
            merged_hotwords.extend(hotwords)
        hotwords_str = ", ".join(dict.fromkeys(w.strip() for w in merged_hotwords if w.strip())) or None

        audio_in = audio_16k.astype(np.float32, copy=False)
        if eff_pad_end_ms > 0:
            pad_samples = int(16000 * (eff_pad_end_ms / 1000.0))
            audio_in = np.pad(audio_in, (0, pad_samples), mode="constant")

        t0 = time.perf_counter()
        use_fallback_ladder = isinstance(eff_temp, (list, tuple)) and len(eff_temp) > 1
        segments_iter, info = model.transcribe(
            audio_in,
            language=eff_language,
            beam_size=eff_beam,
            best_of=3 if use_fallback_ladder else 1,
            initial_prompt=eff_prompt,
            hotwords=hotwords_str,
            condition_on_previous_text=False,
            vad_filter=False,
            temperature=eff_temp,
            compression_ratio_threshold=self.stt_cfg.compression_ratio_threshold,
            log_prob_threshold=self.stt_cfg.log_prob_threshold,
            no_speech_threshold=self.stt_cfg.no_speech_threshold,
            repetition_penalty=self.stt_cfg.repetition_penalty,
            word_timestamps=eff_word_ts,
        )
        segments_out: list[TranscriptSegment] = []
        texts: list[str] = []
        for seg in segments_iter:
            txt = seg.text.strip()
            if txt:
                texts.append(txt)
                words_out: list[TranscriptWord] = []
                if eff_word_ts and getattr(seg, "words", None):
                    for w in seg.words:
                        w_txt = str(getattr(w, "word", "")).strip()
                        if not w_txt:
                            continue
                        words_out.append(
                            TranscriptWord(
                                word=w_txt,
                                start_s=round(float(w.start), 3),
                                end_s=round(float(w.end), 3),
                                probability=round(float(w.probability), 4),
                            )
                        )
                segments_out.append(
                    TranscriptSegment(
                        start_s=round(float(seg.start), 3),
                        end_s=round(float(seg.end), 3),
                        text=txt,
                        avg_logprob=round(float(seg.avg_logprob), 3),
                        no_speech_prob=round(float(seg.no_speech_prob), 3),
                        compression_ratio=round(float(seg.compression_ratio), 3),
                        words=words_out,
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (elapsed_ms / 1000.0) / max(duration_s, 1e-4)
        raw_text = " ".join(texts).strip()
        result = TranscriptionResult(
            text=raw_text,
            raw_text=raw_text,
            refined_text=raw_text,
            language=getattr(info, "language", eff_language or "en") or "en",
            language_probability=round(float(getattr(info, "language_probability", 1.0)), 3),
            duration_s=round(duration_s, 3),
            inference_ms=round(elapsed_ms, 2),
            rtf=round(rtf, 4),
            profile=self.name,
            segments=segments_out,
        )
        if refine:
            return assess_uncertainty_and_refine(
                result,
                cfg=self.stt_cfg.refiner,
                vocabulary=merged_hotwords or None,
            )
        return result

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

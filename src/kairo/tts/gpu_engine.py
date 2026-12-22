"""Optional heavy GPU-tier TTS engines (Chatterbox-Turbo 350M & Qwen3-TTS 0.6B) for 6GB+ VRAM GPUs."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from kairo.audio.dsp import apply_fade, float32_to_pcm16_bytes, peak_normalize, resample_audio
from kairo.core.types import TtsChunk, VoiceProfile
from kairo.tts.base import TTSEngine
from kairo.tts.text_normalizer import clean_text_for_speech, has_devanagari

logger = logging.getLogger(__name__)


def cuda_status() -> dict[str, Any]:
    """Inspect local CUDA GPU availability and VRAM without failing if CPU-only torch is installed."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda_available": True,
                "device_name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
            }
    except Exception as exc:
        logger.debug("CUDA probe skipped: %s", exc)
    return {"cuda_available": False, "device_name": None, "vram_gb": 0.0}


class GpuHeavyTtsEngine(TTSEngine):
    """Unified wrapper for heavy GPU-tier voices (Chatterbox-Turbo & Qwen3-TTS) on RTX 3050 6GB+."""

    name = "gpu_heavy"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chatterbox_model = None
        self._qwen_model = None

    def _require_cuda(self, min_vram_gb: float = 4.0) -> None:
        info = cuda_status()
        if not info["cuda_available"]:
            raise RuntimeError(
                "This heavy GPU voice requires a CUDA GPU (e.g., NVIDIA RTX 3050 6GB+) and PyTorch with CUDA. "
                "Install the optional GPU backend packages (`chatterbox-tts` or `qwen-tts`) in a separate CUDA environment, or select a CPU voice."
            )
        if info["vram_gb"] < min_vram_gb:
            raise RuntimeError(
                f"GPU '{info['device_name']}' has {info['vram_gb']} GB VRAM; "
                f"this voice requires at least {min_vram_gb} GB VRAM."
            )

    def _ensure_chatterbox(self):
        if self._chatterbox_model is not None:
            return self._chatterbox_model
        with self._lock:
            if self._chatterbox_model is not None:
                return self._chatterbox_model
            self._require_cuda(min_vram_gb=4.0)
            try:
                from chatterbox.tts_turbo import ChatterboxTurboTTS
            except ImportError as exc:
                raise RuntimeError(
                    "Chatterbox-Turbo is not installed. Run `uv pip install chatterbox-tts` on your GPU environment."
                ) from exc
            t0 = time.perf_counter()
            self._chatterbox_model = ChatterboxTurboTTS.from_pretrained(device="cuda")
            logger.info("Loaded Chatterbox-Turbo (CUDA) in %.2fs", time.perf_counter() - t0)
            return self._chatterbox_model

    def _ensure_qwen3(self, model_id: str):
        if self._qwen_model is not None:
            return self._qwen_model
        with self._lock:
            if self._qwen_model is not None:
                return self._qwen_model
            self._require_cuda(min_vram_gb=4.0)
            try:
                import torch
                from qwen_tts import Qwen3TTSModel
            except ImportError as exc:
                raise RuntimeError(
                    "Qwen3-TTS is not installed. Run `uv pip install qwen-tts` on your GPU environment."
                ) from exc
            t0 = time.perf_counter()
            self._qwen_model = Qwen3TTSModel.from_pretrained(
                model_id,
                device_map="cuda:0",
                dtype=torch.float16,
            )
            logger.info("Loaded %s (CUDA fp16) in %.2fs", model_id, time.perf_counter() - t0)
            return self._qwen_model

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

        t0 = time.perf_counter()
        if voice.engine == "gpu_chatterbox":
            model = self._ensure_chatterbox()
            wav_tensor = model.generate(cleaned)
            audio = wav_tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)
            src_sr = int(getattr(model, "sr", 24000))
            seg_lang = "en"
        elif voice.engine == "gpu_qwen3":
            model_id = voice.gpu_model_id or "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
            model = self._ensure_qwen3(model_id)
            lang_label = "Hindi" if (language == "hi" or has_devanagari(cleaned)) else "English"
            wavs, src_sr = model.generate_custom_voice(
                text=cleaned,
                language=lang_label,
                speaker=voice.gpu_speaker or "Ryan",
                instruct=voice.gpu_instruct or "Speak naturally with warm human expression.",
            )
            audio = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            seg_lang = "hi" if lang_label == "Hindi" else "en"
        else:
            raise ValueError(f"Unsupported GPU engine: {voice.engine}")

        if src_sr != 24000:
            audio = resample_audio(audio, src_sr, 24000)
        audio = apply_fade(peak_normalize(audio, target_peak=0.90), 24000, fade_ms=6.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        yield TtsChunk(
            audio_pcm16=float32_to_pcm16_bytes(audio),
            sample_rate=24000,
            text_segment=cleaned,
            segment_language=seg_lang,
            engine=voice.engine,
            chunk_index=0,
            synthesis_ms=round(elapsed_ms, 2),
        )

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            **cuda_status(),
            "chatterbox_loaded": self._chatterbox_model is not None,
            "qwen3_loaded": self._qwen_model is not None,
        }

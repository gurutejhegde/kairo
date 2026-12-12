"""Real-time neural speech enhancement using sherpa-onnx GTCRN."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from voice_platform.audio.dsp import remove_dc_offset

logger = logging.getLogger(__name__)


class SpeechDenoiser:
    """Wraps sherpa-onnx GTCRN speech denoiser with graceful pass-through fallback."""

    def __init__(self, model_path: Path | None, enabled: bool = True, num_threads: int = 2) -> None:
        self.enabled = enabled
        self.model_path = model_path
        self.num_threads = num_threads
        self._denoiser = None
        self.backend_name = "passthrough"

        if enabled and model_path is not None and model_path.exists():
            self._load_model(model_path, num_threads)
        elif enabled:
            logger.warning("GTCRN denoiser model missing at %s; running pass-through DSP.", model_path)

    def _load_model(self, model_path: Path, num_threads: int) -> None:
        try:
            import sherpa_onnx

            cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                    gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                        model=str(model_path)
                    ),
                    num_threads=num_threads,
                    provider="cpu",
                )
            )
            if not cfg.validate():
                raise ValueError("Invalid GTCRN denoiser configuration")
            self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(cfg)
            self.backend_name = "gtcrn-onnx"
            logger.info("Loaded GTCRN speech denoiser (%s)", model_path.name)
        except Exception as exc:
            logger.warning("Failed to initialize GTCRN denoiser (%s); falling back to pass-through.", exc)
            self._denoiser = None
            self.backend_name = "passthrough"

    def process(self, audio: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, float]:
        """Denoise mono float32 audio. Returns (enhanced_audio, elapsed_ms)."""
        if audio.size == 0:
            return audio, 0.0
        cleaned = remove_dc_offset(audio)
        if not self.enabled or self._denoiser is None:
            return cleaned, 0.0

        t0 = time.perf_counter()
        result = self._denoiser(cleaned.tolist(), sample_rate)
        out = np.asarray(result.samples, dtype=np.float32)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms

"""Silero VAD ONNX frame-level voice activity detector (supports Silero v4 & v5 ONNX graphs)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class SileroVadProcessor:
    """Stateful 32ms-frame (512 samples @ 16kHz) Silero VAD processor on CPU."""

    FRAME_SAMPLES_16K = 512

    def __init__(self, model_path: Path | None, sample_rate: int = 16000, num_threads: int = 1) -> None:
        self.sample_rate = sample_rate
        self.model_path = model_path
        self._session: ort.InferenceSession | None = None
        self._is_v5 = False
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self.backend_name = "energy-fallback"

        if model_path is not None and model_path.exists():
            self._load(model_path, num_threads)
        else:
            logger.warning("Silero VAD model missing at %s; using energy fallback.", model_path)

    def _load(self, model_path: Path, num_threads: int) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        input_names = {inp.name for inp in self._session.get_inputs()}
        self._is_v5 = "state" in input_names
        self.backend_name = f"silero-onnx-{'v5' if self._is_v5 else 'v4'}"
        logger.info("Loaded Silero VAD (%s)", self.backend_name)

    def reset(self) -> None:
        self._state.fill(0.0)
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)

    def clone(self) -> SileroVadProcessor:
        """Create an independent stateful copy sharing the loaded ONNX session."""
        proc = SileroVadProcessor.__new__(SileroVadProcessor)
        proc.sample_rate = self.sample_rate
        proc.model_path = self.model_path
        proc._session = self._session
        proc._is_v5 = self._is_v5
        proc._state = np.zeros((2, 1, 128), dtype=np.float32)
        proc._h = np.zeros((2, 1, 64), dtype=np.float32)
        proc._c = np.zeros((2, 1, 64), dtype=np.float32)
        proc._context = np.zeros((1, 64), dtype=np.float32)
        proc.backend_name = self.backend_name
        return proc

    def speech_probability(self, frame: np.ndarray) -> float:
        """Compute speech probability [0.0, 1.0] for a 512-sample float32 mono 16kHz frame."""
        if frame.size == 0:
            return 0.0
        if frame.size < self.FRAME_SAMPLES_16K:
            padded = np.zeros(self.FRAME_SAMPLES_16K, dtype=np.float32)
            padded[: frame.size] = frame
            frame = padded
        elif frame.size > self.FRAME_SAMPLES_16K:
            frame = frame[: self.FRAME_SAMPLES_16K]

        if self._session is None:
            rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64)))
            return min(1.0, rms / 0.04)

        x = frame.astype(np.float32, copy=False)[np.newaxis, :]
        if self._is_v5:
            x_ctx = np.concatenate([self._context, x], axis=1)
            sr = np.array(self.sample_rate, dtype=np.int64)
            out, new_state = self._session.run(
                None,
                {"input": x_ctx, "state": self._state, "sr": sr},
            )
            self._state = new_state
            self._context = x_ctx[:, -64:]
            return float(out[0][0])

        sr = np.array([self.sample_rate], dtype=np.int64)
        out, hn, cn = self._session.run(
            None,
            {"input": x, "sr": sr, "h": self._h, "c": self._c},
        )
        self._h = hn
        self._c = cn
        return float(out[0][0])

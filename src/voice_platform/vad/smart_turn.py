"""Semantic + prosodic end-of-turn detection using Pipecat Smart Turn v3 ONNX and Hinglish heuristics."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from voice_platform.core.types import TurnPrediction

logger = logging.getLogger(__name__)

# Trailing words/particles that strongly signal the speaker is mid-thought in English or Hinglish.
_INCOMPLETE_TRAILING_WORDS = {
    # English connectors/fillers
    "and", "or", "but", "so", "because", "if", "when", "while", "though", "although",
    "that", "which", "who", "uh", "um", "er", "erm", "like", "basically", "actually",
    "to", "for", "with", "about", "of", "in", "on", "at", "the", "a", "an",
    # Hindi / Hinglish connectors & particles
    "aur", "ya", "lekin", "magar", "par", "kyunki", "ki", "toh", "matlab", "jaise",
    "agar", "jab", "phir", "isliye", "waise", "acha", "matlab...", "vo", "woh",
    "और", "या", "लेकिन", "मगर", "क्योंकि", "कि", "तो", "मतलब", "अगर", "जब", "फिर",
}

_COMPLETE_ENDINGS_RE = re.compile(r"[.?!।]$")


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    if isinstance(freq, (int, float)):
        if freq >= min_log_hertz:
            return float(min_log_mel + np.log(freq / min_log_hertz) * logstep)
        return float(3.0 * freq / 200.0)
    mels = 3.0 * freq / 200.0
    mask = freq >= min_log_hertz
    mels[mask] = min_log_mel + np.log(freq[mask] / min_log_hertz) * logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freqs = 200.0 * mels / 3.0
    mask = mels >= min_log_mel
    freqs[mask] = min_log_hertz * np.exp(logstep * (mels[mask] - min_log_mel))
    return freqs


def _build_whisper_mel_filters(
    n_fft: int = 400, n_mels: int = 80, sample_rate: int = 16000
) -> np.ndarray:
    """Exact Slaney-normalized mel filterbank matching HuggingFace WhisperFeatureExtractor."""
    n_freqs = 1 + n_fft // 2
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_min = _hz_to_mel_slaney(0.0)
    mel_max = _hz_to_mel_slaney(sample_rate / 2.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    filter_diff = np.diff(hz_pts)
    slopes = np.expand_dims(hz_pts, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = (-slopes[:, :-2]) / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    fb *= np.expand_dims(enorm, 0)
    return fb.T.astype(np.float32)  # (80, 201)


class SmartTurnDetector:
    """Evaluates whether a paused user utterance is prosodically and semantically complete."""

    TARGET_SECONDS = 8
    TARGET_SAMPLES = 16000 * TARGET_SECONDS

    def __init__(
        self,
        model_path: Path | None,
        enabled: bool = True,
        complete_threshold: float = 0.55,
        num_threads: int = 2,
    ) -> None:
        self.enabled = enabled
        self.complete_threshold = complete_threshold
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "input_features"
        self._mel_filters = _build_whisper_mel_filters()
        self._hann = np.hanning(400 + 1)[:-1].astype(np.float32)
        self.backend_name = "heuristic-only"

        if enabled and model_path is not None and model_path.exists():
            self._load(model_path, num_threads)
        elif enabled:
            logger.warning("Smart Turn ONNX model missing at %s; using linguistic heuristic.", model_path)

    def _load(self, model_path: Path, num_threads: int) -> None:
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.backend_name = "smart-turn-v3-onnx"
            logger.info("Loaded Smart Turn v3 ONNX model (%s)", model_path.name)
        except Exception as exc:
            logger.warning("Failed to load Smart Turn ONNX (%s); using heuristic fallback.", exc)
            self._session = None

    def _extract_whisper_features(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute (1, 80, 800) Whisper log-mel spectrogram for the trailing 8 seconds."""
        if audio_16k.size > self.TARGET_SAMPLES:
            wav = audio_16k[-self.TARGET_SAMPLES :]
        elif audio_16k.size < self.TARGET_SAMPLES:
            wav = np.zeros(self.TARGET_SAMPLES, dtype=np.float32)
            wav[-audio_16k.size :] = audio_16k
        else:
            wav = audio_16k

        # Pad 200 samples on both sides for centered 400-pt STFT with hop=160 -> 801 frames -> drop last to 800
        padded = np.pad(wav, (200, 200), mode="reflect")
        n_frames = 800
        hop = 160
        idx = np.arange(400)[None, :] + np.arange(n_frames)[:, None] * hop
        frames = padded[idx] * self._hann[None, :]
        stft = np.fft.rfft(frames, n=400, axis=1)
        magnitudes = (np.abs(stft) ** 2).T  # (201, 800)
        mel_spec = self._mel_filters @ magnitudes
        log_spec = np.log10(np.maximum(mel_spec, 1e-10))
        log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec[np.newaxis, :, :].astype(np.float32)

    @staticmethod
    def linguistic_completeness(partial_text: str) -> tuple[bool | None, str]:
        """Check Hinglish/English trailing token cues without forcing hard cutoffs."""
        cleaned = partial_text.strip()
        if not cleaned:
            return None, "empty"
        words = re.findall(r"[\w\u0900-\u097F']+", cleaned.lower())
        if not words:
            return None, "no_words"
        last_word = words[-1]
        if last_word in _INCOMPLETE_TRAILING_WORDS:
            return False, f"trailing_connector:{last_word}"
        if _COMPLETE_ENDINGS_RE.search(cleaned) and len(words) >= 2:
            return True, "terminal_punctuation"
        return None, "neutral"

    def predict(
        self,
        audio_16k: np.ndarray,
        silence_ms: float,
        partial_text: str = "",
        soft_wait_ms: float = 420.0,
        max_incomplete_wait_ms: float = 1550.0,
    ) -> TurnPrediction:
        """Predict turn completion from Smart Turn v3 audio prosody + linguistic cues."""
        if silence_ms >= max_incomplete_wait_ms:
            return TurnPrediction(
                is_complete=True,
                probability=1.0,
                silence_ms=silence_ms,
                reason="max_wait_ceiling",
            )

        ling_complete, ling_reason = self.linguistic_completeness(partial_text)
        prob = 0.5
        elapsed_ms = 0.0

        if self.enabled and self._session is not None and audio_16k.size >= 3200:
            t0 = time.perf_counter()
            feats = self._extract_whisper_features(audio_16k)
            out = self._session.run(None, {self._input_name: feats})
            prob = float(out[0][0][0])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        else:
            # Acoustic fallback: scale confidence by silence duration
            prob = min(0.95, max(0.1, (silence_ms - 180.0) / 700.0))

        # Combine acoustic prosody prediction with linguistic connector check
        if ling_complete is False and silence_ms < max_incomplete_wait_ms * 0.85:
            adjusted_prob = min(prob, self.complete_threshold - 0.15)
            return TurnPrediction(
                is_complete=False,
                probability=round(adjusted_prob, 4),
                silence_ms=silence_ms,
                inference_ms=round(elapsed_ms, 2),
                reason=ling_reason,
            )

        if ling_complete is True and silence_ms >= soft_wait_ms * 0.75:
            adjusted_prob = max(prob, self.complete_threshold + 0.15)
            return TurnPrediction(
                is_complete=True,
                probability=round(adjusted_prob, 4),
                silence_ms=silence_ms,
                inference_ms=round(elapsed_ms, 2),
                reason=ling_reason,
            )

        is_done = prob >= self.complete_threshold and silence_ms >= soft_wait_ms
        return TurnPrediction(
            is_complete=is_done,
            probability=round(prob, 4),
            silence_ms=silence_ms,
            inference_ms=round(elapsed_ms, 2),
            reason="smart_turn_audio" if self._session is not None else "silence_threshold",
        )

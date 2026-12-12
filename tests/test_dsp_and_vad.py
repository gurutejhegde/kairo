"""Tests for audio DSP utilities, Silero VAD, and Smart Turn completeness."""

import numpy as np

from voice_platform.audio.dsp import (
    decode_audio_bytes,
    encode_wav_bytes,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
    resample_audio,
)
from voice_platform.vad.smart_turn import SmartTurnDetector


def test_pcm_wav_roundtrip_and_resample():
    t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
    sine = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    pcm = float32_to_pcm16_bytes(sine)
    back = pcm16_bytes_to_float32(pcm)
    assert np.allclose(sine, back, atol=1e-3)

    wav_bytes = encode_wav_bytes(sine, 16000)
    decoded, sr = decode_audio_bytes(wav_bytes, target_sr=24000)
    assert sr == 24000
    assert abs(decoded.size - 12000) <= 5

    down = resample_audio(decoded, 24000, 16000)
    assert abs(down.size - 8000) <= 5


def test_smart_turn_linguistic_incomplete_wait():
    det = SmartTurnDetector(model_path=None, enabled=True)
    # Trailing Hindi/Hinglish connector should prevent early cutoff at 450ms
    pred = det.predict(
        audio_16k=np.zeros(16000, dtype=np.float32),
        silence_ms=450.0,
        partial_text="I was thinking ki",
        soft_wait_ms=420.0,
        max_incomplete_wait_ms=1550.0,
    )
    assert pred.is_complete is False
    assert "trailing_connector" in pred.reason

    # Exceeding max ceiling forces completion
    pred_ceil = det.predict(
        audio_16k=np.zeros(16000, dtype=np.float32),
        silence_ms=1600.0,
        partial_text="I was thinking ki",
        soft_wait_ms=420.0,
        max_incomplete_wait_ms=1550.0,
    )
    assert pred_ceil.is_complete is True
    assert pred_ceil.reason == "max_wait_ceiling"

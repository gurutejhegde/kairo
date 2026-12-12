"""Audio DSP primitives: format conversion, resampling, normalization, and echo ducking."""

from __future__ import annotations

import io
import math
import wave

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert signed 16-bit little-endian PCM bytes to float32 in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Convert float32 audio in [-1.0, 1.0] to signed 16-bit PCM bytes."""
    if audio.size == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High-quality polyphase resampling."""
    if src_sr == dst_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(src_sr, dst_sr)
    up = dst_sr // gcd
    down = src_sr // gcd
    return resample_poly(audio.astype(np.float32, copy=False), up, down).astype(np.float32)


def ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Collapse multi-channel audio (N, C) or (C, N) to mono float32."""
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    if audio.shape[0] < audio.shape[1] and audio.shape[0] <= 8:
        return np.mean(audio, axis=0, dtype=np.float32)
    return np.mean(audio, axis=1, dtype=np.float32)


def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    """Remove DC bias cleanly without altering speech dynamics."""
    if audio.size == 0:
        return audio
    return (audio - float(np.mean(audio))).astype(np.float32)


def rms_energy(audio: np.ndarray) -> float:
    """Return root-mean-square amplitude."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))


def peak_normalize(audio: np.ndarray, target_peak: float = 0.92) -> np.ndarray:
    """Gentle peak normalization to prevent clipping while preserving dynamic range."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio
    if peak > target_peak or peak < 0.25:
        gain = min(target_peak / peak, 4.0)
        return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)
    return audio.astype(np.float32, copy=False)


def apply_fade(audio: np.ndarray, sample_rate: int, fade_ms: float = 8.0) -> np.ndarray:
    """Apply short cosine fade-in/out to prevent clicks on chunk boundaries or barge-in."""
    n_fade = int(sample_rate * (fade_ms / 1000.0))
    if n_fade <= 1 or audio.size < n_fade * 2:
        return audio
    out = audio.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade, dtype=np.float32)))
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def decode_audio_bytes(data: bytes, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG/MP3 bytes into mono float32 at target_sr."""
    bio = io.BytesIO(data)
    audio, sr = sf.read(bio, dtype="float32", always_2d=False)
    mono = ensure_mono(np.asarray(audio, dtype=np.float32))
    if sr != target_sr:
        mono = resample_audio(mono, sr, target_sr)
    return mono, target_sr


def encode_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float32 audio as 16-bit PCM WAV bytes."""
    pcm = float32_to_pcm16_bytes(audio)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def encode_audio_format(audio: np.ndarray, sample_rate: int, fmt: str = "wav") -> bytes:
    """Encode mono float32 audio into wav, pcm, flac, or ogg."""
    fmt_lower = fmt.lower()
    if fmt_lower == "pcm":
        return float32_to_pcm16_bytes(audio)
    if fmt_lower == "wav":
        return encode_wav_bytes(audio, sample_rate)
    buf = io.BytesIO()
    subtype = "VORBIS" if fmt_lower == "ogg" else None
    sf.write(buf, audio, sample_rate, format=fmt_lower.upper(), subtype=subtype)
    return buf.getvalue()

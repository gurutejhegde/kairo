#!/usr/bin/env python3
"""Reproducible English ASR evaluation harness for Kairo.

Computes exact Word Error Rate (WER), Character Error Rate (CER), inference latency,
real-time factor (RTF), word-level confidence, and uncertain-word counts across:
- Baseline config (`hinglish-balanced`, auto-lang, Hinglish prompt, beam=3, temp=0.0)
- Upgraded English config (`english-balanced`, lang='en', English prompt, beam=5, temp fallback)
- Optional downloaded models (e.g. `english-turbo`)
- Preprocessing ablation: raw vs GTCRN utterance-denoised vs GTCRN chunk-denoised

Supports:
1. `--manifest path/to/manifest.json` with manually verified human recordings:
   `[{"id": "...", "audio_path": "clip.wav", "reference": "...", "accent": "uk", "condition": "clean"}]`
2. Default `--synthetic-proxy` mode using Kairo's local Kokoro voices across US/UK
   accents and clean / quiet / noisy / technical / fast-speech conditions.
   Synthetic proxy results are ALWAYS labeled as such in the JSON output.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairo.audio.dsp import (
    decode_audio_bytes,
    normalize_speech_rms,
    pcm16_bytes_to_float32,
    resample_audio,
)
from kairo.config import load_config
from kairo.session.manager import PlatformRuntime

_NORM_RE = re.compile(r"[^a-z0-9'\s]+")


def normalize_for_wer(text: str) -> str:
    lowered = text.lower().replace("-", " ")
    cleaned = _NORM_RE.sub(" ", lowered)
    return " ".join(cleaned.split())


def levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def wer(reference: str, hypothesis: str) -> float:
    r_words = normalize_for_wer(reference).split()
    h_words = normalize_for_wer(hypothesis).split()
    if not r_words:
        return 0.0 if not h_words else 1.0
    return levenshtein(r_words, h_words) / len(r_words)


def cer(reference: str, hypothesis: str) -> float:
    r_chars = normalize_for_wer(reference)
    h_chars = normalize_for_wer(hypothesis)
    if not r_chars:
        return 0.0 if not h_chars else 1.0
    return levenshtein(r_chars, h_chars) / len(r_chars)


@dataclass
class EvalSample:
    sample_id: str
    audio_16k: np.ndarray
    reference: str
    accent: str
    condition: str
    source: str


def _add_noise_snr(audio: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(audio.astype(np.float64) ** 2))
    if sig_power <= 1e-12:
        return audio
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    # Approximate fan/room low-frequency colored noise via moving average of white noise
    white = rng.standard_normal(audio.size)
    kernel = np.ones(11, dtype=np.float64) / 11.0
    colored = np.convolve(white, kernel, mode="same")
    c_power = float(np.mean(colored**2))
    noise = colored * np.sqrt(noise_power / max(c_power, 1e-12))
    return np.clip(audio + noise.astype(np.float32), -1.0, 1.0).astype(np.float32)


def _synth_proxy_samples(runtime: PlatformRuntime) -> list[EvalSample]:
    cases = [
        (
            "us_clean_conv",
            "en_heart_female",
            1.0,
            "us",
            "clean",
            "Could you summarize my calendar for tomorrow afternoon and check if three thirty is still open?",
        ),
        (
            "uk_clean_tech",
            "en_british_emma",
            1.03,
            "uk",
            "clean_tech",
            "We need to deploy the FastAPI service with PostgreSQL migrations, WebSocket streaming, and ONNX quantization before Friday.",
        ),
        (
            "us_male_fast",
            "en_deep_fenrir",
            1.22,
            "us",
            "fast",
            "Honestly, the latency bottleneck wasn't the network at all; it was thread contention across the efficiency cores.",
        ),
        (
            "uk_male_long_pause",
            "en_british_george",
            1.0,
            "uk",
            "long_pause",
            "First, inspect the baseline metrics. Then, compare raw audio against denoised audio, because suppressing quiet consonants can quietly hurt word accuracy.",
        ),
        (
            "uk_noisy_10db",
            "en_british_alice",
            1.0,
            "uk",
            "noisy_10db",
            "Please keep the temperature schedule conservative and flag any ambiguous words instead of guessing what the speaker meant.",
        ),
        (
            "us_quiet_farfield",
            "en_sarah_female",
            1.0,
            "us",
            "quiet_farfield",
            "Remember to run the regression tests after changing the voice activity thresholds or the decoding parameters.",
        ),
    ]
    samples: list[EvalSample] = []
    for cid, voice, speed, accent, cond, text in cases:
        chunks = list(runtime.tts.synthesize_stream(text, voice_id=voice, language="en", speed=speed))
        audio_24k = pcm16_bytes_to_float32(b"".join(c.audio_pcm16 for c in chunks))
        audio_16k = resample_audio(audio_24k, 24000, 16000)
        if cond == "noisy_10db":
            audio_16k = _add_noise_snr(audio_16k, snr_db=10.0)
        elif cond == "quiet_farfield":
            audio_16k = _add_noise_snr((audio_16k * 0.14).astype(np.float32), snr_db=16.0, seed=7)
        samples.append(
            EvalSample(
                sample_id=cid,
                audio_16k=audio_16k,
                reference=text,
                accent=accent,
                condition=cond,
                source="synthetic_kokoro_proxy",
            )
        )
    return samples


def _load_manifest_samples(manifest_path: Path) -> list[EvalSample]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    samples: list[EvalSample] = []
    for item in raw:
        audio_path = Path(item["audio_path"])
        if not audio_path.is_absolute():
            audio_path = base / audio_path
        audio_16k, _ = decode_audio_bytes(audio_path.read_bytes(), target_sr=16000)
        samples.append(
            EvalSample(
                sample_id=str(item["id"]),
                audio_16k=audio_16k,
                reference=str(item["reference"]),
                accent=str(item.get("accent", "unknown")),
                condition=str(item.get("condition", "unknown")),
                source="human_manifest",
            )
        )
    return samples


def _preprocess(runtime: PlatformRuntime, audio: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if mode == "raw":
        return audio, 0.0
    if mode == "raw_agc":
        out = normalize_speech_rms(audio)
        return out, (time.perf_counter() - t0) * 1000.0
    if mode == "gtcrn_utterance":
        den, ms = runtime.denoiser.process(audio, 16000)
        return normalize_speech_rms(den), ms
    if mode == "gtcrn_chunk":
        parts = []
        total_ms = 0.0
        for off in range(0, audio.size, 512):
            chunk = audio[off : off + 512]
            den, ms = runtime.denoiser.process(chunk, 16000)
            parts.append(den)
            total_ms += ms
        return normalize_speech_rms(np.concatenate(parts)), total_ms
    raise ValueError(f"Unknown preprocess mode: {mode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Kairo English ASR accuracy (WER/CER/latency).")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to manually verified JSON manifest.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/asr_eval_results.json"),
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    cfg = load_config()
    runtime = PlatformRuntime(cfg)

    if args.manifest is not None:
        samples = _load_manifest_samples(args.manifest)
        eval_source = f"human_manifest:{args.manifest}"
    else:
        if not runtime.tts.kokoro.model_path.exists():
            raise SystemExit("Kokoro model missing and no --manifest supplied.")
        samples = _synth_proxy_samples(runtime)
        eval_source = "synthetic_kokoro_proxy (use --manifest for real human recordings)"

    # Build comparable configs using downloaded models
    runs: list[dict[str, object]] = [
        {
            "name": "baseline_hinglish_balanced_raw",
            "profile": "hinglish-balanced",
            "preprocess": "raw",
            "language": None,
            "beam_size": 3,
            "word_timestamps": False,
            "temperature": 0.0,
            "pad_end_ms": 0,
        },
        {
            "name": "english_balanced_raw_agc",
            "profile": "english-balanced",
            "preprocess": "raw_agc",
            "language": "en",
            "beam_size": 5,
            "word_timestamps": True,
            "temperature": None,
            "pad_end_ms": 250,
        },
        {
            "name": "english_balanced_gtcrn_utterance",
            "profile": "english-balanced",
            "preprocess": "gtcrn_utterance",
            "language": "en",
            "beam_size": 5,
            "word_timestamps": True,
            "temperature": None,
            "pad_end_ms": 250,
        },
        {
            "name": "english_balanced_gtcrn_chunk",
            "profile": "english-balanced",
            "preprocess": "gtcrn_chunk",
            "language": "en",
            "beam_size": 5,
            "word_timestamps": True,
            "temperature": None,
            "pad_end_ms": 250,
        },
    ]
    if runtime.stt.get("english-turbo").info().get("downloaded"):
        runs.append(
            {
                "name": "english_turbo_raw_agc",
                "profile": "english-turbo",
                "preprocess": "raw_agc",
                "language": "en",
                "beam_size": 5,
                "word_timestamps": True,
                "temperature": None,
                "pad_end_ms": 250,
            }
        )

    report: dict[str, object] = {
        "source": eval_source,
        "num_samples": len(samples),
        "runs": [],
    }

    for run in runs:
        engine = runtime.stt.get(str(run["profile"]))
        if not engine.info().get("downloaded"):
            continue
        engine.ensure_loaded()
        # Warmup once
        engine.transcribe(samples[0].audio_16k[:16000], language="en", beam_size=1, word_timestamps=False)

        per_sample = []
        wers, cers, lats, rtfs = [], [], [], []
        for s in samples:
            pre_audio, pre_ms = _preprocess(runtime, s.audio_16k, str(run["preprocess"]))
            res = engine.transcribe(
                pre_audio,
                language=run["language"],  # type: ignore[arg-type]
                beam_size=int(run["beam_size"]),
                word_timestamps=bool(run["word_timestamps"]),
                temperature=run["temperature"],  # type: ignore[arg-type]
                pad_end_ms=int(run["pad_end_ms"]),
            )
            w = wer(s.reference, res.text)
            c = cer(s.reference, res.text)
            total_ms = pre_ms + res.inference_ms
            wers.append(w)
            cers.append(c)
            lats.append(total_ms)
            rtfs.append(res.rtf)
            per_sample.append(
                {
                    "id": s.sample_id,
                    "accent": s.accent,
                    "condition": s.condition,
                    "wer": round(w, 4),
                    "cer": round(c, 4),
                    "inference_ms": round(res.inference_ms, 1),
                    "preprocess_ms": round(pre_ms, 1),
                    "rtf": res.rtf,
                    "avg_word_prob": res.avg_word_probability,
                    "uncertain_words": [uw.word for uw in res.uncertain_words],
                    "needs_clarification": res.needs_clarification,
                    "reference": s.reference,
                    "hypothesis": res.text,
                }
            )

        summary = {
            "name": run["name"],
            "profile": run["profile"],
            "preprocess": run["preprocess"],
            "avg_wer": round(sum(wers) / len(wers), 4),
            "avg_cer": round(sum(cers) / len(cers), 4),
            "avg_total_ms": round(sum(lats) / len(lats), 1),
            "avg_rtf": round(sum(rtfs) / len(rtfs), 4),
            "samples": per_sample,
        }
        report["runs"].append(summary)
        print(
            f"{run['name']:36s} | WER={summary['avg_wer']*100:5.2f}% | "
            f"CER={summary['avg_cer']*100:5.2f}% | avg={summary['avg_total_ms']:6.1f}ms | RTF={summary['avg_rtf']:.3f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

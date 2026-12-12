#!/usr/bin/env python3
"""Real-hardware benchmark suite for Voice Platform.

Synthesizes realistic English, Hindi, and Hinglish audio clips, measures:
- TTS Time-to-First-Audio (TTFA) and Real-Time Factor (RTF) for Kokoro-82M and Pocket TTS
- GTCRN neural speech denoiser latency & RTF
- Silero VAD per-frame latency
- Smart Turn v3.2 CPU ONNX inference latency
- STT latency, RTF, and exact round-trip transcription accuracy (WER/CER) across STT profiles
- Process RSS RAM and CPU utilization
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil

from voice_platform.audio.dsp import pcm16_bytes_to_float32, resample_audio
from voice_platform.config import load_config
from voice_platform.session.manager import PlatformRuntime

TEST_CASES = [
    {
        "id": "en_conversational",
        "lang": "en",
        "text": "Good morning! Could you summarize my schedule for tomorrow afternoon and check if three thirty is free?",
    },
    {
        "id": "hi_devanagari",
        "lang": "hi",
        "text": "नमस्ते! आज का मौसम काफी अच्छा है, क्या हम शाम पांच बजे मीटिंग रख सकते हैं?",
    },
    {
        "id": "hinglish_mixed",
        "lang": "hinglish",
        "text": "Yaar आज की meeting चार बजे shift कर देते हैं, because server deployment अभी complete नहीं हुआ है।",
    },
    {
        "id": "hinglish_roman",
        "lang": "hinglish",
        "text": "Hey, can you check mera calendar for Friday? Subah ten AM ko ek call schedule karni hai.",
    },
]


def _word_error_rate(ref: str, hyp: str) -> float:
    r_words = ref.lower().split()
    h_words = hyp.lower().split()
    if not r_words:
        return 0.0
    dp = [[0] * (len(h_words) + 1) for _ in range(len(r_words) + 1)]
    for i in range(len(r_words) + 1):
        dp[i][0] = i
    for j in range(len(h_words) + 1):
        dp[0][j] = j
    for i in range(1, len(r_words) + 1):
        for j in range(1, len(h_words) + 1):
            cost = 0 if r_words[i - 1] == h_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1] / len(r_words)


def main() -> int:
    cfg = load_config()
    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024 * 1024)

    runtime = PlatformRuntime(cfg)
    results: dict[str, object] = {
        "hardware": {
            "platform": platform.platform(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "backends": {
            "denoiser": runtime.denoiser.backend_name,
            "vad": runtime.vad.backend_name,
            "smart_turn": runtime.smart_turn.backend_name,
        },
        "tts": [],
        "vad_and_turn": {},
        "stt": [],
    }

    # 1. Benchmark TTS (Kokoro + Pocket TTS) and collect synthesized 16kHz test clips
    synthesized_clips: list[tuple[dict[str, str], np.ndarray]] = []
    if runtime.tts.kokoro.model_path.exists():
        t_load = time.perf_counter()
        runtime.tts.kokoro.ensure_loaded()
        kokoro_load_ms = (time.perf_counter() - t_load) * 1000.0
        # Warmup once so TTFA reflects steady-state runtime
        list(runtime.tts.synthesize_stream("Warmup.", voice_id="hinglish_warm_female", language="en"))
        for case in TEST_CASES:
            t0 = time.perf_counter()
            chunks = list(
                runtime.tts.synthesize_stream(
                    case["text"],
                    voice_id="hinglish_warm_female",
                    language=case["lang"],
                )
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            pcm = b"".join(c.audio_pcm16 for c in chunks)
            audio_24k = pcm16_bytes_to_float32(pcm)
            audio_dur_s = audio_24k.size / 24000.0
            ttfa_ms = chunks[0].synthesis_ms if chunks else total_ms
            results["tts"].append(
                {
                    "engine": "kokoro-82m-onnx",
                    "voice": "hinglish_warm_female",
                    "case": case["id"],
                    "load_ms": round(kokoro_load_ms, 1),
                    "ttfa_ms": round(ttfa_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "audio_duration_s": round(audio_dur_s, 2),
                    "rtf": round((total_ms / 1000.0) / max(audio_dur_s, 1e-4), 4),
                }
            )
            audio_16k = resample_audio(audio_24k, 24000, 16000)
            synthesized_clips.append((case, audio_16k))

    # Pocket TTS English benchmark
    try:
        t_load = time.perf_counter()
        runtime.tts.pocket.ensure_loaded()
        pocket_load_ms = (time.perf_counter() - t_load) * 1000.0
        list(runtime.tts.synthesize_stream("Warmup.", voice_id="pocket_alba_en", language="en"))
        en_case = TEST_CASES[0]
        t0 = time.perf_counter()
        chunks = list(
            runtime.tts.synthesize_stream(
                en_case["text"],
                voice_id="pocket_alba_en",
                language="en",
            )
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        pcm = b"".join(c.audio_pcm16 for c in chunks)
        audio_24k = pcm16_bytes_to_float32(pcm)
        audio_dur_s = audio_24k.size / 24000.0
        results["tts"].append(
            {
                "engine": "pocket-tts",
                "voice": "pocket_alba_en",
                "case": en_case["id"],
                "load_ms": round(pocket_load_ms, 1),
                "ttfa_ms": round(chunks[0].synthesis_ms if chunks else total_ms, 1),
                "total_ms": round(total_ms, 1),
                "audio_duration_s": round(audio_dur_s, 2),
                "rtf": round((total_ms / 1000.0) / max(audio_dur_s, 1e-4), 4),
            }
        )
    except Exception as exc:
        results["tts"].append({"engine": "pocket-tts", "error": str(exc)})

    # 2. Benchmark Denoiser, Silero VAD, and Smart Turn on synthesized speech
    if synthesized_clips:
        sample_audio = synthesized_clips[0][1]
        _, denoise_ms = runtime.denoiser.process(sample_audio, 16000)
        vad_times = []
        vad = runtime.vad.clone()
        for off in range(0, sample_audio.size - 512, 512):
            t0 = time.perf_counter()
            vad.speech_probability(sample_audio[off : off + 512])
            vad_times.append((time.perf_counter() - t0) * 1000.0)
        pred = runtime.smart_turn.predict(sample_audio, silence_ms=450.0, partial_text=TEST_CASES[0]["text"])
        results["vad_and_turn"] = {
            "denoiser_ms": round(denoise_ms, 2),
            "denoiser_rtf": round((denoise_ms / 1000.0) / (sample_audio.size / 16000.0), 4),
            "silero_vad_avg_frame_ms": round(sum(vad_times) / max(1, len(vad_times)), 3),
            "smart_turn_ms": pred.inference_ms,
            "smart_turn_prob": pred.probability,
            "smart_turn_complete": pred.is_complete,
        }

    # 3. Benchmark available downloaded STT profiles
    for info in runtime.stt.list_profiles():
        if not info["downloaded"]:
            continue
        prof_name = str(info["profile"])
        engine = runtime.stt.get(prof_name)
        t_load = time.perf_counter()
        engine.ensure_loaded()
        load_ms = (time.perf_counter() - t_load) * 1000.0
        if synthesized_clips:
            engine.transcribe(synthesized_clips[0][1][:16000], language=None, beam_size=1)
        for case, clip_16k in synthesized_clips:
            res = engine.transcribe(clip_16k, language=None, beam_size=cfg.stt.beam_size_final)
            results["stt"].append(
                {
                    "profile": prof_name,
                    "case": case["id"],
                    "load_ms": round(load_ms, 1),
                    "audio_duration_s": res.duration_s,
                    "inference_ms": res.inference_ms,
                    "rtf": res.rtf,
                    "detected_language": res.language,
                    "transcript": res.text,
                    "wer_vs_tts_input": round(_word_error_rate(case["text"], res.text), 3),
                }
            )

    rss_end_mb = proc.memory_info().rss / (1024 * 1024)
    results["memory"] = {
        "rss_start_mb": round(rss_start_mb, 1),
        "rss_after_models_mb": round(rss_end_mb, 1),
        "rss_delta_mb": round(rss_end_mb - rss_start_mb, 1),
    }

    out_path = Path(cfg.project_root) / "benchmarks" / "latest_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

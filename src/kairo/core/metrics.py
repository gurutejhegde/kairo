"""Lightweight runtime telemetry and hardware metrics."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import psutil


@dataclass
class LatencyWindow:
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=200))

    def record(self, value_ms: float) -> None:
        self.samples.append(value_ms)

    def summary(self) -> dict[str, float]:
        if not self.samples:
            return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
        ordered = sorted(self.samples)
        n = len(ordered)
        return {
            "count": n,
            "avg_ms": round(sum(ordered) / n, 2),
            "p50_ms": round(ordered[n // 2], 2),
            "p95_ms": round(ordered[min(n - 1, int(n * 0.95))], 2),
        }


class PlatformMetrics:
    """Thread-safe metrics collector for STT, TTS, VAD, turn detection, and system RAM/CPU."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._process = psutil.Process(os.getpid())
        self.stt_latency = LatencyWindow()
        self.tts_ttfa = LatencyWindow()
        self.smart_turn_latency = LatencyWindow()
        self.denoiser_latency = LatencyWindow()
        self.total_transcriptions = 0
        self.total_syntheses = 0
        self.total_interruptions = 0
        self.active_sessions = 0

    def record_stt(self, ms: float) -> None:
        with self._lock:
            self.total_transcriptions += 1
            self.stt_latency.record(ms)

    def record_tts_ttfa(self, ms: float) -> None:
        with self._lock:
            self.total_syntheses += 1
            self.tts_ttfa.record(ms)

    def record_smart_turn(self, ms: float) -> None:
        with self._lock:
            self.smart_turn_latency.record(ms)

    def record_denoiser(self, ms: float) -> None:
        with self._lock:
            self.denoiser_latency.record(ms)

    def record_interruption(self) -> None:
        with self._lock:
            self.total_interruptions += 1

    def session_opened(self) -> None:
        with self._lock:
            self.active_sessions += 1

    def session_closed(self) -> None:
        with self._lock:
            self.active_sessions = max(0, self.active_sessions - 1)

    def snapshot(self) -> dict[str, object]:
        mem_info = self._process.memory_info()
        vm = psutil.virtual_memory()
        with self._lock:
            return {
                "uptime_s": round(time.time() - self._started_at, 1),
                "active_sessions": self.active_sessions,
                "counts": {
                    "transcriptions": self.total_transcriptions,
                    "syntheses": self.total_syntheses,
                    "interruptions": self.total_interruptions,
                },
                "latencies": {
                    "stt_ms": self.stt_latency.summary(),
                    "tts_ttfa_ms": self.tts_ttfa.summary(),
                    "smart_turn_ms": self.smart_turn_latency.summary(),
                    "denoiser_ms": self.denoiser_latency.summary(),
                },
                "system": {
                    "process_rss_mb": round(mem_info.rss / (1024 * 1024), 1),
                    "process_cpu_percent": self._process.cpu_percent(interval=None),
                    "system_ram_used_gb": round((vm.total - vm.available) / (1024**3), 2),
                    "system_ram_available_gb": round(vm.available / (1024**3), 2),
                    "system_cpu_percent": psutil.cpu_percent(interval=None),
                },
            }

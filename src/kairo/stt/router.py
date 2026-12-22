"""STT router managing available speech recognition profiles."""

from __future__ import annotations

import threading

from kairo.config import PlatformConfig
from kairo.stt.whisper_engine import FasterWhisperEngine


class SttRouter:
    """Registry and lazy-loader for configured STT profiles."""

    def __init__(self, cfg: PlatformConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._engines: dict[str, FasterWhisperEngine] = {}
        for name, profile in cfg.stt.profiles.items():
            local_dir = cfg.resolve_path(profile.local_dir)
            self._engines[name] = FasterWhisperEngine(
                profile_name=name,
                profile_cfg=profile,
                model_path=local_dir,
                cpu_threads=cfg.stt.cpu_threads,
                stt_cfg=cfg.stt,
            )

    @property
    def default_profile(self) -> str:
        return self._cfg.stt.default_profile

    def list_profiles(self) -> list[dict[str, object]]:
        return [eng.info() for eng in self._engines.values()]

    def get(self, profile: str | None = None) -> FasterWhisperEngine:
        key = profile or self._cfg.stt.default_profile
        if key not in self._engines:
            raise KeyError(f"Unknown STT profile '{key}'. Available: {list(self._engines)}")
        return self._engines[key]

    def preload_default(self) -> None:
        with self._lock:
            self.get(self._cfg.stt.default_profile).ensure_loaded()

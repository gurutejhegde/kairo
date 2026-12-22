"""Voice registry and unified TTS router across Kokoro-82M and Pocket TTS."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from kairo.audio.dsp import decode_audio_bytes, encode_wav_bytes
from kairo.config import PlatformConfig
from kairo.core.types import TtsChunk, VoiceProfile
from kairo.tts.gpu_engine import GpuHeavyTtsEngine
from kairo.tts.kokoro_engine import KokoroTtsEngine
from kairo.tts.pocket_engine import PocketTtsEngine
from kairo.tts.text_normalizer import has_devanagari

logger = logging.getLogger(__name__)


class VoiceRegistry:
    """Manages pre-built, blended, and consented cloned voice profiles."""

    def __init__(self, registry_path: Path, cloned_dir: Path) -> None:
        self.registry_path = registry_path
        self.cloned_dir = cloned_dir
        self.cloned_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._voices: dict[str, VoiceProfile] = {}
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self._voices.clear()
            if self.registry_path.exists():
                payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
                for item in payload.get("voices", []):
                    vp = VoiceProfile(**item)
                    self._voices[vp.id] = vp

            cloned_meta = self.cloned_dir / "cloned_voices.json"
            if cloned_meta.exists():
                payload = json.loads(cloned_meta.read_text(encoding="utf-8"))
                for item in payload.get("voices", []):
                    vp = VoiceProfile(**item)
                    self._voices[vp.id] = vp

    def _save_cloned(self) -> None:
        cloned = [vp.model_dump() for vp in self._voices.values() if vp.is_cloned or vp.kokoro_blend]
        # Persist custom blended & cloned voices separately from default config/voices.json
        base_ids: set[str] = set()
        if self.registry_path.exists():
            base_ids = {v["id"] for v in json.loads(self.registry_path.read_text(encoding="utf-8")).get("voices", [])}
        custom = [item for item in cloned if item["id"] not in base_ids]
        cloned_meta = self.cloned_dir / "cloned_voices.json"
        cloned_meta.write_text(json.dumps({"voices": custom}, indent=2), encoding="utf-8")

    def list_voices(self) -> list[VoiceProfile]:
        with self._lock:
            return list(self._voices.values())

    def get(self, voice_id: str) -> VoiceProfile:
        with self._lock:
            if voice_id not in self._voices:
                raise KeyError(f"Unknown voice '{voice_id}'. Available: {list(self._voices)}")
            return self._voices[voice_id]

    def register_blend(
        self,
        voice_id: str,
        name: str,
        weights: dict[str, float],
        description: str = "",
        languages: list[str] | None = None,
    ) -> VoiceProfile:
        if not weights:
            raise ValueError("Blend weights cannot be empty")
        with self._lock:
            vp = VoiceProfile(
                id=voice_id,
                name=name,
                engine="kokoro",
                languages=languages or ["en", "hi", "hinglish"],
                description=description or f"Custom blended Kokoro voice: {weights}",
                license="Apache-2.0",
                sample_rate=24000,
                kokoro_blend=weights,
                created_at=time.time(),
            )
            self._voices[voice_id] = vp
            self._save_cloned()
            return vp

    def register_cloned_voice(
        self,
        voice_id: str,
        name: str,
        audio_bytes: bytes,
        consent_confirmed: bool,
        consent_note: str,
        description: str = "",
    ) -> VoiceProfile:
        if not consent_confirmed:
            raise PermissionError(
                "Voice cloning requires explicit consent_confirmed=true attestation from the speaker."
            )
        mono, sr = decode_audio_bytes(audio_bytes, target_sr=24000)
        duration_s = mono.size / float(sr)
        if duration_s < 2.0 or duration_s > 30.0:
            raise ValueError(
                f"Reference audio must be between 2s and 30s (got {duration_s:.1f}s)."
            )

        wav_path = self.cloned_dir / f"{voice_id}.wav"
        wav_path.write_bytes(encode_wav_bytes(mono, sr))

        with self._lock:
            vp = VoiceProfile(
                id=voice_id,
                name=name,
                engine="pocket_tts",
                languages=["en"],
                description=description or "User-supplied consented cloned voice (Pocket TTS)",
                license="MIT (user-supplied voice sample)",
                sample_rate=24000,
                reference_audio_path=str(wav_path),
                is_cloned=True,
                consent_confirmed=True,
                consent_note=consent_note,
                created_at=time.time(),
            )
            self._voices[voice_id] = vp
            self._save_cloned()
            return vp

    def delete_voice(self, voice_id: str) -> None:
        with self._lock:
            vp = self._voices.get(voice_id)
            if vp is None:
                raise KeyError(f"Unknown voice '{voice_id}'")
            if vp.reference_audio_path:
                Path(vp.reference_audio_path).unlink(missing_ok=True)
            del self._voices[voice_id]
            self._save_cloned()


class TtsRouter:
    """Routes TTS requests across Kokoro-82M (bilingual/Hinglish) and Pocket TTS (English/cloning)."""

    def __init__(self, cfg: PlatformConfig) -> None:
        self.cfg = cfg
        self.registry = VoiceRegistry(
            registry_path=cfg.resolve_path(cfg.models.voices_registry),
            cloned_dir=cfg.resolve_path(cfg.models.cloned_voices_dir),
        )
        self.kokoro = KokoroTtsEngine(
            cfg=cfg.tts.kokoro,
            model_path=cfg.resolve_path(cfg.tts.kokoro.model_path),
            voices_path=cfg.resolve_path(cfg.tts.kokoro.voices_path),
        )
        self.pocket = PocketTtsEngine(cfg=cfg.tts.pocket_tts)
        self.gpu = GpuHeavyTtsEngine()

    def resolve_voice(self, voice_id: str | None) -> VoiceProfile:
        target = voice_id or self.cfg.tts.default_voice
        try:
            return self.registry.get(target)
        except KeyError:
            # Allow direct Kokoro preset IDs (e.g., af_heart, hf_alpha) for OpenAI API compatibility
            return VoiceProfile(
                id=target,
                name=target,
                engine="kokoro",
                languages=["en", "hi"],
                license="Apache-2.0",
                kokoro_en_voice=target,
                kokoro_hi_voice="hf_alpha" if not target.startswith("h") else target,
            )

    def synthesize_stream(
        self,
        text: str,
        voice_id: str | None = None,
        language: str = "auto",
        speed: float = 1.0,
    ) -> Iterator[TtsChunk]:
        voice = self.resolve_voice(voice_id)
        # If text contains Devanagari and user picked a Pocket TTS voice, transparently route to Kokoro Hindi fallback
        if voice.engine == "pocket_tts" and (has_devanagari(text) or language in ("hi", "hinglish")):
            logger.info("Devanagari/Hindi detected; routing segment via Kokoro bilingual fallback.")
            fallback = self.resolve_voice(self.cfg.tts.default_voice)
            yield from self.kokoro.synthesize_stream(text, fallback, language=language, speed=speed)
            return

        if voice.engine in ("gpu_chatterbox", "gpu_qwen3"):
            yield from self.gpu.synthesize_stream(text, voice, language=language, speed=speed)
            return

        if voice.engine == "pocket_tts":
            yield from self.pocket.synthesize_stream(text, voice, language=language, speed=speed)
            return

        yield from self.kokoro.synthesize_stream(text, voice, language=language, speed=speed)

    def preload_default(self) -> None:
        if self.cfg.tts.kokoro.enabled and self.kokoro.model_path.exists():
            self.kokoro.ensure_loaded()

    def info(self) -> dict[str, object]:
        return {
            "default_voice": self.cfg.tts.default_voice,
            "voice_count": len(self.registry.list_voices()),
            "kokoro": self.kokoro.info(),
            "pocket_tts": self.pocket.info(),
            "gpu_heavy": self.gpu.info(),
        }

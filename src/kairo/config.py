"""Configuration management for the local Kairo voice platform."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def resolve_project_root() -> Path:
    """Resolve the project root directory containing config/default.yaml."""
    cwd = Path.cwd()
    if (cwd / "config" / "default.yaml").exists():
        return cwd
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "config" / "default.yaml").exists():
        return pkg_root
    return cwd


class ServiceConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    api_version: str = "v1"
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:*", "http://127.0.0.1:*"])


class ModelsConfig(BaseModel):
    models_dir: str = "models"
    voices_registry: str = "config/voices.json"
    cloned_voices_dir: str = "data/cloned_voices"


class DenoiserConfig(BaseModel):
    enabled: bool = True
    mode: Literal["chunk", "utterance", "off"] = "utterance"
    model_path: str = "models/gtcrn/gtcrn_simple.onnx"
    num_threads: int = 2


class EchoGuardConfig(BaseModel):
    enabled: bool = True
    ducking_attenuation: float = 0.35
    post_tts_grace_ms: int = 180


class AudioConfig(BaseModel):
    input_sample_rate: int = 16000
    output_sample_rate: int = 24000
    frame_ms: int = 32
    denoiser: DenoiserConfig = Field(default_factory=DenoiserConfig)
    echo_guard: EchoGuardConfig = Field(default_factory=EchoGuardConfig)


class SileroVadConfig(BaseModel):
    model_path: str = "models/vad/silero_vad.onnx"
    speech_threshold: float = 0.62
    min_rms_energy: float = 0.008
    speech_onset_ms: int = 96
    barge_in_threshold: float = 0.74
    barge_in_min_speech_ms: int = 192
    min_speech_ms: int = 260
    min_silence_ms: int = 380
    pre_speech_pad_ms: int = 224


class SmartTurnConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/smart_turn/smart-turn-v3.2-cpu.onnx"
    complete_threshold: float = 0.55
    soft_wait_ms: int = 420
    max_incomplete_wait_ms: int = 1550
    num_threads: int = 2


class VadConfig(BaseModel):
    silero: SileroVadConfig = Field(default_factory=SileroVadConfig)
    smart_turn: SmartTurnConfig = Field(default_factory=SmartTurnConfig)


class SttProfileConfig(BaseModel):
    engine: str = "faster-whisper"
    model_id: str
    local_dir: str
    compute_type: str = "int8"
    default_language: str | None = None
    initial_prompt: str = ""
    beam_size_final: int | None = None
    temperature_fallback: list[float] | None = None
    hotwords: list[str] = Field(default_factory=list)


class SttRefinerConfig(BaseModel):
    enabled: bool = True
    uncertain_word_threshold: float = 0.55
    low_logprob_threshold: float = -0.75
    clarification_uncertain_ratio: float = 0.35
    canonicalize_vocabulary: bool = True
    vocabulary: list[str] = Field(default_factory=list)


class SttConfig(BaseModel):
    default_profile: str = "english-balanced"
    default_language_mode: Literal["auto", "en", "hi", "hinglish"] = "en"
    cpu_threads: int = 4
    beam_size_partial: int = 1
    beam_size_final: int = 5
    streaming_partial_interval_ms: int = 420
    word_timestamps: bool = True
    pad_end_ms: int = 250
    temperature_fallback: list[float] = Field(default_factory=lambda: [0.0, 0.2, 0.4])
    compression_ratio_threshold: float = 2.4
    log_prob_threshold: float = -1.0
    no_speech_threshold: float = 0.6
    repetition_penalty: float = 1.0
    hotwords: list[str] = Field(default_factory=list)
    refiner: SttRefinerConfig = Field(default_factory=SttRefinerConfig)
    profiles: dict[str, SttProfileConfig] = Field(default_factory=dict)


class KokoroTtsConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/tts/kokoro/kokoro-v1.0.onnx"
    voices_path: str = "models/tts/kokoro/voices-v1.0.bin"
    default_en_voice: str = "bf_emma"
    default_hi_voice: str = "hf_alpha"
    speed: float = 1.03


class PocketTtsConfig(BaseModel):
    enabled: bool = True
    language: str = "english"
    sampler_decode_steps: int = 1
    quantize: bool = True
    require_consent_for_cloning: bool = True


class TtsConfig(BaseModel):
    default_voice: str = "en_british_emma"
    streaming_chunk_chars: int = 110
    first_clause_max_chars: int = 65
    kokoro: KokoroTtsConfig = Field(default_factory=KokoroTtsConfig)
    pocket_tts: PocketTtsConfig = Field(default_factory=PocketTtsConfig)


class LimitsConfig(BaseModel):
    max_audio_seconds: int = 120
    max_tts_chars: int = 4000
    max_concurrent_sessions: int = 8


class PlatformConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KAIRO_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=resolve_project_root)
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)

    def resolve_path(self, path_str: str | Path) -> Path:
        path = Path(path_str)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> PlatformConfig:
    """Load YAML configuration merged with environment overrides."""
    root = resolve_project_root()
    default_file = root / "config" / "default.yaml"
    raw: dict[str, Any] = {}
    if default_file.exists():
        raw = yaml.safe_load(default_file.read_text(encoding="utf-8")) or {}

    if config_path is not None:
        custom_file = Path(config_path)
        if not custom_file.is_absolute():
            custom_file = root / custom_file
        if custom_file.exists():
            custom_raw = yaml.safe_load(custom_file.read_text(encoding="utf-8")) or {}
            raw = _deep_merge(raw, custom_raw)

    raw["project_root"] = root
    return PlatformConfig(**raw)

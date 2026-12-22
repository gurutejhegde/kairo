"""Core typed domain models for STT, TTS, voices, turn-taking, and streaming events."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    WAIT_TURN_COMPLETE = "wait_turn_complete"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


class LanguageMode(StrEnum):
    AUTO = "auto"
    ENGLISH = "en"
    HINDI = "hi"
    HINGLISH = "hinglish"


class TranscriptWord(BaseModel):
    word: str
    start_s: float
    end_s: float
    probability: float


class TranscriptSegment(BaseModel):
    start_s: float
    end_s: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    words: list[TranscriptWord] = Field(default_factory=list)


class TranscriptionResult(BaseModel):
    text: str
    language: str
    language_probability: float = 1.0
    duration_s: float = 0.0
    inference_ms: float = 0.0
    rtf: float = 0.0
    profile: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)
    # Accuracy / intelligence metadata (backward-compatible defaults)
    raw_text: str = ""
    refined_text: str = ""
    uncertain_words: list[TranscriptWord] = Field(default_factory=list)
    avg_word_probability: float | None = None
    needs_clarification: bool = False
    refinement_applied: bool = False
    refinement_notes: list[str] = Field(default_factory=list)


class TurnPrediction(BaseModel):
    is_complete: bool
    probability: float
    silence_ms: float
    inference_ms: float = 0.0
    reason: str = "acoustic"


class VoiceProfile(BaseModel):
    id: str
    name: str
    engine: Literal["kokoro", "pocket_tts", "gpu_chatterbox", "gpu_qwen3"]
    languages: list[str] = Field(default_factory=lambda: ["en"])
    gender: Literal["female", "male", "neutral"] = "neutral"
    description: str = ""
    license: str = ""
    sample_rate: int = 24000
    gpu_only: bool = False
    min_vram_gb: float | None = None
    # Kokoro fields
    kokoro_en_voice: str | None = None
    kokoro_hi_voice: str | None = None
    kokoro_blend: dict[str, float] | None = None
    default_speed: float = 1.0
    # Pocket TTS / cloning fields
    pocket_voice: str | None = None
    reference_audio_path: str | None = None
    is_cloned: bool = False
    consent_confirmed: bool = False
    consent_note: str | None = None
    created_at: float | None = None
    # Heavy GPU TTS fields
    gpu_model_id: str | None = None
    gpu_speaker: str | None = None
    gpu_instruct: str | None = None


class TtsChunk(BaseModel):
    audio_pcm16: bytes
    sample_rate: int
    text_segment: str
    segment_language: str
    engine: str
    chunk_index: int
    synthesis_ms: float


class SessionConfigUpdate(BaseModel):
    stt_profile: str | None = None
    language_mode: LanguageMode | None = None
    voice: str | None = None
    speed: float | None = None
    denoiser_enabled: bool | None = None
    smart_turn_enabled: bool | None = None
    barge_in_enabled: bool | None = None
    audio_output_encoding: Literal["binary_pcm16", "base64_pcm16"] = "binary_pcm16"
    initial_prompt: str | None = None
    denoise_mode: Literal["chunk", "utterance", "off"] | None = None
    hotwords: list[str] | None = None
    word_timestamps: bool | None = None
    refine_transcript: bool | None = None


class ServerEvent(BaseModel):
    type: str
    session_id: str
    seq: int
    ts_ms: int
    data: dict[str, Any] = Field(default_factory=dict)

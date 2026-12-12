"""Abstract base classes for STT and TTS engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import Any

import numpy as np

from voice_platform.core.types import TranscriptionResult, TtsChunk, VoiceProfile


class STTEngine(ABC):
    """Pluggable Speech-to-Text engine interface."""

    name: str

    @abstractmethod
    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        prompt: str | None = None,
        beam_size: int = 3,
    ) -> TranscriptionResult:
        """Transcribe mono 16kHz float32 audio."""

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Return model metadata and load status."""


class TTSEngine(ABC):
    """Pluggable Text-to-Speech engine interface."""

    name: str

    @abstractmethod
    def synthesize_stream(
        self,
        text: str,
        voice: VoiceProfile,
        language: str = "auto",
        speed: float = 1.0,
    ) -> Iterator[TtsChunk]:
        """Synchronously yield streaming audio chunks for the given text."""

    async def synthesize_async_stream(
        self,
        text: str,
        voice: VoiceProfile,
        language: str = "auto",
        speed: float = 1.0,
    ) -> AsyncIterator[TtsChunk]:
        """Default async wrapper around synchronous chunk streaming."""
        for chunk in self.synthesize_stream(text, voice, language=language, speed=speed):
            yield chunk

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Return engine metadata and readiness."""

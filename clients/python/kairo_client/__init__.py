"""Reusable Python SDK for external AI agents connecting to Kairo."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Self

import httpx
import websockets


class KairoClient:
    """Async HTTP + WebSocket client for external Python AI agents connecting to Kairo."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765") -> None:
        self.base_url = base_url.rstrip("/")
        self.ws_url = self.base_url.replace("http://", "ws://").replace("https://", "wss://")

    async def health(self) -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as client:
            r = await client.get("/v1/health")
            r.raise_for_status()
            return r.json()

    async def list_voices(self) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10.0) as client:
            r = await client.get("/v1/voices")
            r.raise_for_status()
            return r.json()["voices"]

    async def transcribe_file(
        self,
        audio_path: str | Path,
        model: str = "hinglish-balanced",
        language: str | None = None,
        response_format: str = "verbose_json",
    ) -> dict[str, Any]:
        path = Path(audio_path)
        audio_bytes = await asyncio.to_thread(path.read_bytes)
        async with httpx.AsyncClient(base_url=self.base_url, timeout=60.0) as client:
            data = {"model": model, "response_format": response_format}
            if language:
                data["language"] = language
            r = await client.post(
                "/v1/audio/transcriptions", data=data, files={"file": (path.name, audio_bytes)}
            )
            r.raise_for_status()
            return r.json() if response_format != "text" else {"text": r.text}

    async def synthesize_speech(
        self,
        text: str,
        voice: str = "en_british_emma",
        response_format: str = "wav",
        language: str = "auto",
        speed: float = 1.0,
    ) -> bytes:
        async with httpx.AsyncClient(base_url=self.base_url, timeout=60.0) as client:
            r = await client.post(
                "/v1/audio/speech",
                json={
                    "input": text,
                    "voice": voice,
                    "response_format": response_format,
                    "language": language,
                    "speed": speed,
                },
            )
            r.raise_for_status()
            return r.content

    async def clone_voice(
        self,
        voice_id: str,
        name: str,
        audio_path: str | Path,
        consent_confirmed: bool,
        consent_note: str,
    ) -> dict[str, Any]:
        path = Path(audio_path)
        audio_bytes = await asyncio.to_thread(path.read_bytes)
        async with httpx.AsyncClient(base_url=self.base_url, timeout=30.0) as client:
            r = await client.post(
                "/v1/voices/clone",
                data={
                    "voice_id": voice_id,
                    "name": name,
                    "consent_confirmed": str(consent_confirmed).lower(),
                    "consent_note": consent_note,
                },
                files={"audio_file": (path.name, audio_bytes)},
            )
            r.raise_for_status()
            return r.json()

    def realtime_session(self) -> RealtimeVoiceSession:
        return RealtimeVoiceSession(f"{self.ws_url}/v1/realtime")


class RealtimeVoiceSession:
    """Full-duplex WebSocket wrapper for streaming mic audio, receiving STT events, and streaming TTS."""

    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self._ws = None
        self._send_lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        self._ws = await websockets.connect(self.ws_url, max_size=8 * 1024 * 1024)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._ws is not None:
            await self._ws.close()

    async def update_session(self, **kwargs: Any) -> None:
        await self._send_json({"type": "session.update", "data": kwargs})

    async def send_pcm16(self, pcm16_bytes: bytes) -> None:
        assert self._ws is not None
        async with self._send_lock:
            await self._ws.send(pcm16_bytes)

    async def commit_audio(self) -> None:
        await self._send_json({"type": "audio.commit"})

    async def speak(self, text: str, final: bool = True, replace: bool = False) -> None:
        await self._send_json(
            {"type": "tts.synthesize", "data": {"text": text, "final": final, "replace": replace}}
        )

    async def send_token(self, delta: str, final: bool = False) -> None:
        await self._send_json({"type": "tts.token", "data": {"delta": delta, "final": final}})

    async def pause(self) -> None:
        await self._send_json({"type": "tts.pause"})

    async def resume(self) -> None:
        await self._send_json({"type": "tts.resume"})

    async def toggle_pause(self) -> None:
        await self._send_json({"type": "tts.toggle_pause"})

    async def interrupt(self, reason: str = "client_cancel") -> None:
        await self._send_json({"type": "tts.cancel", "data": {"reason": reason}})

    async def _send_json(self, payload: dict[str, Any]) -> None:
        assert self._ws is not None
        async with self._send_lock:
            await self._ws.send(json.dumps(payload))

    async def events(self) -> AsyncIterator[dict[str, Any] | bytes]:
        """Yield parsed JSON event dicts and raw PCM16 TTS audio byte chunks."""
        assert self._ws is not None
        async for msg in self._ws:
            if isinstance(msg, bytes):
                yield msg
            else:
                yield json.loads(msg)

    async def run_agent_loop(
        self,
        on_user_utterance: Callable[[dict[str, Any]], AsyncIterator[str]],
        on_audio_chunk: Callable[[bytes], Any],
        on_interrupt: Callable[[], Any] | None = None,
    ) -> None:
        """Connect any streaming LLM/agent generator to this realtime voice session."""
        active_task: asyncio.Task[None] | None = None

        async def _drive_response(stt_event: dict[str, Any]) -> None:
            try:
                async for token in on_user_utterance(stt_event):
                    await self.send_token(token, final=False)
                await self.send_token("", final=True)
            except asyncio.CancelledError:
                await self.interrupt("agent_cancelled")

        async for item in self.events():
            if isinstance(item, bytes):
                await on_audio_chunk(item) if asyncio.iscoroutinefunction(on_audio_chunk) else on_audio_chunk(item)
                continue

            ev_type = item.get("type")
            if ev_type == "tts.interrupted":
                if active_task and not active_task.done():
                    active_task.cancel()
                if on_interrupt:
                    on_interrupt()
            elif ev_type == "stt.final":
                text = item.get("data", {}).get("text", "").strip()
                if text:
                    if active_task and not active_task.done():
                        active_task.cancel()
                    active_task = asyncio.create_task(_drive_response(item["data"]))


VoicePlatformClient = KairoClient

"""WebSocket full-duplex realtime voice session and streaming TTS endpoints."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from kairo.core.types import SessionConfigUpdate
from kairo.session.manager import VoiceSession

logger = logging.getLogger(__name__)
router = APIRouter(tags=["realtime"])


@router.websocket("/realtime")
async def realtime_ws(websocket: WebSocket) -> None:
    """Full-duplex streaming voice WebSocket supporting binary PCM16 + JSON events."""
    runtime = websocket.app.state.runtime
    if runtime.metrics.active_sessions >= runtime.cfg.limits.max_concurrent_sessions:
        await websocket.close(code=1013, reason="Max concurrent sessions reached")
        return

    await websocket.accept()
    send_lock = asyncio.Lock()

    async def on_event(event: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(event, ensure_ascii=False))

    async def on_audio(pcm16_bytes: bytes, meta: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "tts.chunk_meta",
                        "session_id": session.session_id,
                        "data": {**meta, "byte_length": len(pcm16_bytes)},
                    }
                )
            )
            await websocket.send_bytes(pcm16_bytes)

    session = VoiceSession(runtime=runtime, on_event=on_event, on_audio=on_audio)
    await session.start()

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("bytes") is not None:
                await session.push_pcm16(msg["bytes"], sample_rate=runtime.cfg.audio.input_sample_rate)
                continue

            raw_text = msg.get("text")
            if raw_text is None:
                continue

            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError:
                await session._emit("error", {"stage": "protocol", "message": "Invalid JSON frame"})
                continue

            msg_type = payload.get("type", "")
            data = payload.get("data", payload)

            if msg_type == "session.update":
                try:
                    upd = SessionConfigUpdate(**{k: v for k, v in data.items() if k in SessionConfigUpdate.model_fields})
                    cfg_state = session.update_config(upd)
                    await session._emit("session.updated", cfg_state)
                except Exception as exc:
                    await session._emit("error", {"stage": "session.update", "message": str(exc)})

            elif msg_type == "audio.append":
                b64 = data.get("audio_base64", "")
                sr = int(data.get("sample_rate", runtime.cfg.audio.input_sample_rate))
                if b64:
                    await session.push_pcm16(base64.b64decode(b64), sample_rate=sr)

            elif msg_type == "audio.commit":
                await session.commit_audio_now()

            elif msg_type in ("tts.synthesize", "response.create"):
                text = str(data.get("text", ""))
                is_delta = bool(data.get("is_delta", False))
                final = bool(data.get("final", True))
                replace = bool(data.get("replace", False))
                await session.enqueue_tts_text(text, is_token_delta=is_delta, final=final, replace=replace)

            elif msg_type == "tts.token":
                delta = str(data.get("delta", ""))
                final = bool(data.get("final", False))
                await session.enqueue_tts_text(delta, is_token_delta=True, final=final)

            elif msg_type in ("tts.pause", "pause"):
                await session.pause_tts()

            elif msg_type in ("tts.resume", "resume"):
                await session.resume_tts()

            elif msg_type in ("tts.toggle_pause", "toggle_pause"):
                await session.toggle_pause_tts()

            elif msg_type in ("tts.cancel", "response.cancel", "interrupt"):
                await session.interrupt(reason=str(data.get("reason", "client_cancel")))

            elif msg_type == "ping":
                await session._emit("pong", {"client_ts": data.get("ts")})

            else:
                await session._emit("error", {"stage": "protocol", "message": f"Unknown message type: {msg_type}"})

    except WebSocketDisconnect:
        pass
    finally:
        await session.close()


@router.websocket("/tts/stream")
async def tts_stream_ws(websocket: WebSocket) -> None:
    """Dedicated lightweight TTS streaming WebSocket (JSON text -> binary PCM16 chunks)."""
    runtime = websocket.app.state.runtime
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            req = json.loads(raw)
            text = str(req.get("text", "")).strip()
            if not text:
                continue
            voice = str(req.get("voice", runtime.cfg.tts.default_voice))
            language = str(req.get("language", "auto"))
            speed = float(req.get("speed", 1.0))

            chunks = await asyncio.to_thread(
                lambda t=text, v=voice, lang=language, spd=speed: list(
                    runtime.tts.synthesize_stream(t, voice_id=v, language=lang, speed=spd)
                )
            )
            for chunk in chunks:
                await websocket.send_bytes(chunk.audio_pcm16)
            await websocket.send_text(json.dumps({"type": "tts.completed", "chunks": len(chunks)}))
    except WebSocketDisconnect:
        pass

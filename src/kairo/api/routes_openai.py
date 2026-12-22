"""OpenAI-compatible REST endpoints (/v1/audio/transcriptions, /v1/audio/speech, /v1/models)."""

from __future__ import annotations

import asyncio
import time
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from kairo.audio.dsp import (
    decode_audio_bytes,
    encode_audio_format,
    pcm16_bytes_to_float32,
)
from kairo.tts.sentence_stream import StreamingSentenceBuffer

router = APIRouter(tags=["openai-compatible"])

_MEDIA_TYPES = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
}


class SpeechRequest(BaseModel):
    model: str = "tts-1"
    input: str = Field(..., min_length=1, max_length=4000)
    voice: str = "en_british_emma"
    response_format: Literal["wav", "pcm", "flac", "ogg"] = "wav"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    language: str = "auto"
    stream: bool = False


@router.get("/models")
async def list_models(request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    now = int(time.time())
    data = []
    for prof in runtime.stt.list_profiles():
        data.append({"id": prof["profile"], "object": "model", "created": now, "owned_by": "local-stt"})
    data.append({"id": "kokoro-82m", "object": "model", "created": now, "owned_by": "local-tts"})
    data.append({"id": "pocket-tts", "object": "model", "created": now, "owned_by": "local-tts"})
    return {"object": "list", "data": data}


@router.post("/audio/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(None),
    language: str | None = Form(None),
    prompt: str | None = Form(None),
    hotwords: str | None = Form(None),
    word_timestamps: bool | None = Form(None),
    response_format: Literal["json", "text", "verbose_json"] = Form("json"),
    denoise: bool = Form(True),
):
    runtime = request.app.state.runtime
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        audio_16k, _ = await asyncio.to_thread(decode_audio_bytes, raw_bytes, 16000)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {exc}") from exc

    max_samples = runtime.cfg.limits.max_audio_seconds * 16000
    if audio_16k.size > max_samples:
        raise HTTPException(
            status_code=413,
            detail=f"Audio exceeds max length of {runtime.cfg.limits.max_audio_seconds}s.",
        )

    if denoise and runtime.denoiser.backend_name != "passthrough":
        audio_16k, denoise_ms = await asyncio.to_thread(runtime.denoiser.process, audio_16k, 16000)
        if denoise_ms > 0:
            runtime.metrics.record_denoiser(denoise_ms)

    profile_name = model if model and model in runtime.cfg.stt.profiles else None
    engine = runtime.stt.get(profile_name)
    hw_list = [h.strip() for h in hotwords.split(",") if h.strip()] if hotwords else None
    try:
        result = await asyncio.to_thread(
            engine.transcribe,
            audio_16k,
            language,
            prompt,
            runtime.cfg.stt.beam_size_final,
            word_timestamps=word_timestamps,
            hotwords=hw_list,
        )
    except TypeError:
        result = await asyncio.to_thread(
            engine.transcribe,
            audio_16k,
            language,
            prompt,
            runtime.cfg.stt.beam_size_final,
        )
    runtime.metrics.record_stt(result.inference_ms)

    if response_format == "text":
        return PlainTextResponse(result.text)
    if response_format == "verbose_json":
        return result.model_dump()
    return {"text": result.text}


@router.post("/audio/speech")
async def create_speech(payload: SpeechRequest, request: Request):
    runtime = request.app.state.runtime
    if len(payload.input) > runtime.cfg.limits.max_tts_chars:
        raise HTTPException(status_code=400, detail="Input text exceeds max_tts_chars limit.")

    voice_id = payload.voice
    if payload.model in ("pocket_tts", "pocket-tts") and voice_id == runtime.cfg.tts.default_voice:
        voice_id = "pocket_alba_en"

    if payload.stream:
        async def _pcm_stream():
            t0 = time.perf_counter()
            first = True
            chunker = StreamingSentenceBuffer(
                min_clause_chars=18,
                max_clause_chars=runtime.cfg.tts.streaming_chunk_chars,
                first_clause_max_chars=runtime.cfg.tts.first_clause_max_chars,
            )
            clauses = chunker.push(payload.input)
            clauses.extend(chunker.flush())
            for clause in clauses:
                if await request.is_disconnected():
                    break
                chunks = await asyncio.to_thread(
                    lambda c=clause: list(
                        runtime.tts.synthesize_stream(
                            c,
                            voice_id=voice_id,
                            language=payload.language,
                            speed=payload.speed,
                        )
                    )
                )
                for chunk in chunks:
                    if first:
                        runtime.metrics.record_tts_ttfa((time.perf_counter() - t0) * 1000.0)
                        first = False
                    yield chunk.audio_pcm16

        return StreamingResponse(
            _pcm_stream(),
            media_type="audio/pcm",
            headers={"X-Sample-Rate": "24000", "X-Channels": "1", "X-Sample-Format": "s16le"},
        )

    t0 = time.perf_counter()
    chunks = await asyncio.to_thread(
        lambda: list(
            runtime.tts.synthesize_stream(
                payload.input,
                voice_id=voice_id,
                language=payload.language,
                speed=payload.speed,
            )
        )
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No speakable text provided.")

    runtime.metrics.record_tts_ttfa((time.perf_counter() - t0) * 1000.0)
    pcm_all = b"".join(c.audio_pcm16 for c in chunks)
    audio_f32 = pcm16_bytes_to_float32(pcm_all)
    if payload.response_format == "pcm":
        encoded = pcm_all
    else:
        encoded = await asyncio.to_thread(
            encode_audio_format, audio_f32, chunks[0].sample_rate, payload.response_format
        )
    return Response(
        content=encoded,
        media_type=_MEDIA_TYPES[payload.response_format],
        headers={"X-Sample-Rate": str(chunks[0].sample_rate)},
    )

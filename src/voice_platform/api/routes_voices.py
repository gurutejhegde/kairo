"""Voice profile management, blending, and consented voice cloning endpoints."""

from __future__ import annotations

import re

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

router = APIRouter(prefix="/v1/voices", tags=["voices"])

_VOICE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{2,48}$")


class BlendVoiceRequest(BaseModel):
    id: str = Field(..., min_length=2, max_length=48)
    name: str = Field(..., min_length=1, max_length=80)
    weights: dict[str, float]
    description: str = ""
    languages: list[str] = Field(default_factory=lambda: ["en", "hi", "hinglish"])


@router.get("")
async def list_voices(request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    voices = [v.model_dump() for v in runtime.tts.registry.list_voices()]
    return {"voices": voices, "default_voice": runtime.cfg.tts.default_voice}


@router.get("/{voice_id}")
async def get_voice(voice_id: str, request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    try:
        return runtime.tts.registry.get(voice_id).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/blend")
async def blend_voice(payload: BlendVoiceRequest, request: Request) -> dict[str, object]:
    if not _VOICE_ID_RE.match(payload.id):
        raise HTTPException(status_code=400, detail="Invalid voice id; use alphanumeric, _, or -.")
    runtime = request.app.state.runtime
    try:
        vp = runtime.tts.registry.register_blend(
            voice_id=payload.id,
            name=payload.name,
            weights=payload.weights,
            description=payload.description,
            languages=payload.languages,
        )
        return {"voice": vp.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/clone")
async def clone_voice(
    request: Request,
    voice_id: str = Form(...),
    name: str = Form(...),
    consent_confirmed: bool = Form(...),
    consent_note: str = Form(...),
    description: str = Form(""),
    audio_file: UploadFile = File(...),
) -> dict[str, object]:
    if not _VOICE_ID_RE.match(voice_id):
        raise HTTPException(status_code=400, detail="Invalid voice id; use alphanumeric, _, or -.")
    runtime = request.app.state.runtime
    audio_bytes = await audio_file.read()
    if len(audio_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Reference audio exceeds 20 MB limit.")
    try:
        vp = runtime.tts.registry.register_cloned_voice(
            voice_id=voice_id,
            name=name,
            audio_bytes=audio_bytes,
            consent_confirmed=consent_confirmed,
            consent_note=consent_note,
            description=description,
        )
        runtime.tts.pocket.invalidate_voice_cache(voice_id)
        return {"voice": vp.model_dump()}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{voice_id}")
async def delete_voice(voice_id: str, request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    try:
        runtime.tts.registry.delete_voice(voice_id)
        runtime.tts.pocket.invalidate_voice_cache(voice_id)
        return {"deleted": voice_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

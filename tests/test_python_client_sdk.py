"""End-to-end test verifying the reusable Python SDK against the ASGI app."""

from __future__ import annotations

import asyncio
import socket
import threading

import numpy as np
import pytest
import uvicorn

from voice_platform.api.app import create_app
from voice_platform.audio.dsp import encode_wav_bytes, float32_to_pcm16_bytes
from voice_platform.config import load_config
from voice_platform.core.types import TranscriptionResult, TtsChunk


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_python_sdk_http_and_realtime_ws(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients" / "python"))
    from voice_platform_client import VoicePlatformClient

    cfg = load_config()
    cfg.models.cloned_voices_dir = str(tmp_path / "cloned")
    app = create_app(cfg, preload_models=False)
    port = _free_port()

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server startup
    client = VoicePlatformClient(f"http://127.0.0.1:{port}")
    for _ in range(40):
        try:
            h = await client.health()
            if h.get("status") == "ok":
                break
        except Exception:
            await asyncio.sleep(0.05)

    runtime = app.state.runtime

    class _MockStt:
        def transcribe(self, audio_16k, language=None, prompt=None, beam_size=3):
            return TranscriptionResult(text="Aaj ka weather nice hai", language="en", inference_ms=4.0)

    def _mock_tts(text, voice_id=None, language="auto", speed=1.0):
        yield TtsChunk(
            audio_pcm16=float32_to_pcm16_bytes(np.zeros(1200, dtype=np.float32)),
            sample_rate=24000,
            text_segment=text,
            segment_language="en",
            engine="kokoro",
            chunk_index=0,
            synthesis_ms=2.0,
        )

    runtime.stt.get = lambda profile=None: _MockStt()
    runtime.tts.synthesize_stream = _mock_tts

    try:
        voices = await client.list_voices()
        assert len(voices) >= 5

        wav_path = tmp_path / "in.wav"
        wav_path.write_bytes(encode_wav_bytes(np.zeros(16000, dtype=np.float32), 16000))
        stt_res = await client.transcribe_file(wav_path)
        assert stt_res["text"] == "Aaj ka weather nice hai"

        tts_wav = await client.synthesize_speech("Hello yaar!")
        assert tts_wav[:4] == b"RIFF"

        async with client.realtime_session() as session:
            await session.speak("Testing realtime SDK stream.", final=True)
            got_audio = False
            got_done = False
            async for item in session.events():
                if isinstance(item, bytes):
                    got_audio = len(item) > 0
                elif item.get("type") == "tts.completed":
                    got_done = True
                    break
            assert got_audio and got_done
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)

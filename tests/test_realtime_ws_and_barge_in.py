"""WebSocket realtime session & barge-in interruption tests."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from voice_platform.api.app import create_app
from voice_platform.audio.dsp import float32_to_pcm16_bytes
from voice_platform.config import load_config
from voice_platform.core.types import TtsChunk


def test_realtime_ws_tts_stream_and_interrupt(tmp_path):
    cfg = load_config()
    cfg.models.cloned_voices_dir = str(tmp_path / "cloned")
    app = create_app(cfg, preload_models=False)

    with TestClient(app) as client:
        runtime = app.state.runtime

        def _slow_synth(text, voice_id=None, language="auto", speed=1.0):
            pcm = float32_to_pcm16_bytes(np.zeros(2400, dtype=np.float32))
            for i in range(4):
                time.sleep(0.03)
                yield TtsChunk(
                    audio_pcm16=pcm,
                    sample_rate=24000,
                    text_segment=text,
                    segment_language="en",
                    engine="kokoro",
                    chunk_index=i,
                    synthesis_ms=30.0,
                )

        runtime.tts.synthesize_stream = _slow_synth

        with client.websocket_connect("/v1/realtime") as ws:
            created = ws.receive_json()
            assert created["type"] == "session.created"

            ws.send_json({"type": "session.update", "data": {"language_mode": "hinglish"}})
            updated = ws.receive_json()
            assert updated["type"] == "session.updated"
            assert updated["data"]["language_mode"] == "hinglish"

            # Start TTS, then interrupt immediately
            ws.send_json({"type": "tts.synthesize", "data": {"text": "First sentence. Second sentence.", "final": True}})
            started = ws.receive_json()
            assert started["type"] == "tts.started"

            ws.send_json({"type": "tts.cancel", "data": {"reason": "user_barge_in"}})
            seen_interrupt = False
            for _ in range(10):
                msg = ws.receive()
                if msg.get("text"):
                    import json

                    ev = json.loads(msg["text"])
                    if ev["type"] == "tts.interrupted":
                        seen_interrupt = True
                        assert ev["data"]["reason"] == "user_barge_in"
                        break
            assert seen_interrupt

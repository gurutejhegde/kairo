"""WebSocket realtime session & barge-in interruption tests."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from kairo.api.app import create_app
from kairo.audio.dsp import float32_to_pcm16_bytes
from kairo.config import load_config
from kairo.core.types import TtsChunk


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


def test_large_text_splits_into_small_chunks_and_stops_mid_stream(tmp_path):
    cfg = load_config()
    cfg.models.cloned_voices_dir = str(tmp_path / "cloned")
    app = create_app(cfg, preload_models=False)

    synthesized_clauses: list[str] = []

    with TestClient(app) as client:
        runtime = app.state.runtime

        def _track_synth(text, voice_id=None, language="auto", speed=1.0):
            synthesized_clauses.append(text)
            time.sleep(0.05)
            yield TtsChunk(
                audio_pcm16=float32_to_pcm16_bytes(np.zeros(2400, dtype=np.float32)),
                sample_rate=24000,
                text_segment=text,
                segment_language="en",
                engine="kokoro",
                chunk_index=0,
                synthesis_ms=50.0,
            )

        runtime.tts.synthesize_stream = _track_synth

        large_text = (
            "First sentence is short and quick. "
            "Second sentence continues the story. "
            "Third sentence should never run if interrupted. "
            "Fourth sentence is also skipped after cancel."
        )
        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()  # session.created
            ws.send_json({"type": "tts.synthesize", "data": {"text": large_text, "final": True}})
            ws.receive_json()  # tts.started
            # Wait for first chunk audio, then interrupt mid-stream
            got_first_audio = False
            for _ in range(10):
                msg = ws.receive()
                if msg.get("bytes"):
                    got_first_audio = True
                    break
            assert got_first_audio
            ws.send_json({"type": "tts.cancel", "data": {"reason": "mid_stream_stop"}})
            interrupted = False
            for _ in range(10):
                msg = ws.receive()
                if msg.get("text"):
                    import json

                    if json.loads(msg["text"])["type"] == "tts.interrupted":
                        interrupted = True
                        break
            assert interrupted
            assert len(synthesized_clauses) < 4


def test_realtime_ws_pause_resume_and_replace_prevents_overlap(tmp_path):
    import json

    cfg = load_config()
    cfg.models.cloned_voices_dir = str(tmp_path / "cloned")
    app = create_app(cfg, preload_models=False)

    with TestClient(app) as client:
        runtime = app.state.runtime

        def _multi_chunk_synth(text, voice_id=None, language="auto", speed=1.0):
            time.sleep(0.03)
            yield TtsChunk(
                audio_pcm16=float32_to_pcm16_bytes(np.zeros(1200, dtype=np.float32)),
                sample_rate=24000,
                text_segment=text,
                segment_language="en",
                engine="kokoro",
                chunk_index=0,
                synthesis_ms=30.0,
            )

        runtime.tts.synthesize_stream = _multi_chunk_synth

        with client.websocket_connect("/v1/realtime") as ws:
            ws.receive_json()  # session.created

            # 1. Start speech, pause mid-stream, resume, and verify completion
            ws.send_json(
                {
                    "type": "tts.synthesize",
                    "data": {
                        "text": "First clause here. Second clause here. Third clause here.",
                        "final": True,
                        "replace": True,
                    },
                }
            )
            assert ws.receive_json()["type"] == "tts.started"
            ws.send_json({"type": "tts.pause"})

            saw_paused = False
            for _ in range(15):
                msg = ws.receive()
                if msg.get("text") and json.loads(msg["text"])["type"] == "tts.paused":
                    saw_paused = True
                    break
            assert saw_paused

            ws.send_json({"type": "tts.resume"})
            saw_resumed = False
            saw_completed = False
            for _ in range(25):
                msg = ws.receive()
                if msg.get("text"):
                    ev_type = json.loads(msg["text"])["type"]
                    if ev_type == "tts.resumed":
                        saw_resumed = True
                    elif ev_type == "tts.completed":
                        saw_completed = True
                        break
            assert saw_resumed and saw_completed

            # 2. Hitting Play again with replace=True while speaking replaces old utterance cleanly
            ws.send_json(
                {
                    "type": "tts.synthesize",
                    "data": {"text": "Old one. Old two. Old three.", "final": True, "replace": True},
                }
            )
            assert ws.receive_json()["type"] == "tts.started"
            ws.send_json(
                {
                    "type": "tts.synthesize",
                    "data": {"text": "New replacement speech.", "final": True, "replace": True},
                }
            )
            saw_replaced = False
            saw_new_done = False
            for _ in range(25):
                msg = ws.receive()
                if msg.get("text"):
                    ev = json.loads(msg["text"])
                    if ev["type"] == "tts.interrupted" and ev["data"]["reason"] == "replaced_by_new_play":
                        saw_replaced = True
                    elif ev["type"] == "tts.completed":
                        saw_new_done = True
                        break
            assert saw_replaced and saw_new_done

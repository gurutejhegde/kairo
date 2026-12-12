"""Integration tests for downloaded STT, TTS, denoiser, Silero VAD, and Smart Turn models."""

from __future__ import annotations

import pytest

from voice_platform.audio.dsp import pcm16_bytes_to_float32, resample_audio
from voice_platform.config import load_config
from voice_platform.session.manager import PlatformRuntime


def test_real_models_end_to_end_if_downloaded():
    cfg = load_config()
    runtime = PlatformRuntime(cfg)

    if not runtime.tts.kokoro.model_path.exists():
        pytest.skip("Models not downloaded yet; run scripts/download_models.py")

    # 1. Synthesize Hinglish text via Kokoro blended voice
    chunks = list(
        runtime.tts.synthesize_stream(
            "Hello! आज का मौसम बहुत अच्छा है।",
            voice_id="hinglish_warm_female",
            language="hinglish",
        )
    )
    assert len(chunks) >= 2
    pcm = b"".join(c.audio_pcm16 for c in chunks)
    audio_24k = pcm16_bytes_to_float32(pcm)
    assert audio_24k.size > 12000

    # 2. Denoise & run Silero VAD + Smart Turn
    audio_16k = resample_audio(audio_24k, 24000, 16000)
    denoised, _ = runtime.denoiser.process(audio_16k, 16000)
    assert denoised.size > 0

    vad = runtime.vad.clone()
    probs = [vad.speech_probability(denoised[i : i + 512]) for i in range(0, denoised.size - 512, 512)]
    assert max(probs) > 0.5

    pred = runtime.smart_turn.predict(denoised, silence_ms=450.0, partial_text="Hello, aaj ka mausam achha hai.")
    assert 0.0 <= pred.probability <= 1.0

    # 3. Transcribe round-trip via default STT profile
    stt_info = runtime.stt.get().info()
    if stt_info["downloaded"]:
        res = runtime.stt.get().transcribe(denoised)
        assert len(res.text.strip()) > 3


def test_real_acoustic_barge_in_over_websocket(tmp_path):
    """Stream real synthesized speech over WS /v1/realtime while TTS is speaking to trigger acoustic barge-in."""
    from fastapi.testclient import TestClient

    from voice_platform.api.app import create_app

    cfg = load_config()
    cfg.models.cloned_voices_dir = str(tmp_path / "cloned")
    app = create_app(cfg, preload_models=False)

    with TestClient(app) as client:
        rt = app.state.runtime
        if not rt.tts.kokoro.model_path.exists() or not rt.vad._session:
            pytest.skip("Real ONNX models not downloaded")

        # Prepare real speech audio at 16kHz PCM16 to simulate user interrupting
        speech_chunks = list(
            rt.tts.synthesize_stream("Excuse me, stop right there please.", voice_id="en_expressive_bella")
        )
        speech_24k = pcm16_bytes_to_float32(b"".join(c.audio_pcm16 for c in speech_chunks))
        speech_16k = resample_audio(speech_24k, 24000, 16000)
        from voice_platform.audio.dsp import float32_to_pcm16_bytes

        pcm16 = float32_to_pcm16_bytes(speech_16k)

        with client.websocket_connect("/v1/realtime") as ws:
            created = ws.receive_json()
            assert created["type"] == "session.created"

            # Ask assistant to speak a long sentence
            ws.send_json(
                {
                    "type": "tts.synthesize",
                    "data": {
                        "text": "Here is a long explanation about scheduling. First item is Monday morning, second item is Tuesday afternoon, third item is Wednesday evening.",
                        "final": True,
                    },
                }
            )
            started = ws.receive_json()
            assert started["type"] == "tts.started"

            # Stream real user speech frames to trigger Silero VAD barge-in
            interrupted = False
            for off in range(0, len(pcm16), 1024):
                ws.send_bytes(pcm16[off : off + 1024])
            # Drain events looking for tts.interrupted
            for _ in range(40):
                msg = ws.receive()
                if msg.get("text"):
                    import json

                    ev = json.loads(msg["text"])
                    if ev["type"] == "tts.interrupted":
                        interrupted = True
                        assert ev["data"]["reason"] == "barge_in"
                        break
            assert interrupted

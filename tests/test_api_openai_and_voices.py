"""API tests for OpenAI-compatible endpoints, voice management, and consent enforcement."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from kairo.api.app import create_app
from kairo.audio.dsp import encode_wav_bytes, float32_to_pcm16_bytes
from kairo.config import load_config
from kairo.core.types import TranscriptionResult, TtsChunk


class _FakeStt:
    def transcribe(self, audio_16k, language=None, prompt=None, beam_size=3):
        return TranscriptionResult(
            text="Hello yaar test transcript",
            language=language or "en",
            duration_s=len(audio_16k) / 16000.0,
            inference_ms=12.5,
            rtf=0.02,
            profile="fake-stt",
        )


def test_health_voices_and_consent_cloning(tmp_path):
    cfg = load_config()
    cfg.models.cloned_voices_dir = str(tmp_path / "cloned")
    app = create_app(cfg, preload_models=False)

    with TestClient(app) as client:
        r = client.get("/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # Unversioned compatibility routes
        assert client.get("/health").status_code == 200
        assert client.get("/voices").status_code == 200
        assert client.get("/models").status_code == 200

        r = client.get("/v1/voices")
        assert r.status_code == 200
        voices = r.json()["voices"]
        assert any(v["id"] == "hinglish_warm_female" for v in voices)
        hinglish_voices = [v for v in voices if "hinglish" in v["languages"]]
        assert len(hinglish_voices) == 2
        assert {v["gender"] for v in hinglish_voices} == {"female", "male"}
        gpu_voices = [v for v in voices if v.get("gpu_only")]
        assert len(gpu_voices) == 2

        # Invoking a GPU-only voice on a CPU-only host raises a clear RuntimeError
        import pytest

        with pytest.raises(RuntimeError, match="CUDA GPU"):
            list(app.state.runtime.tts.synthesize_stream("Hello", voice_id="gpu_chatterbox_aria"))

        # Blend endpoint
        rb = client.post(
            "/v1/voices/blend",
            json={
                "id": "custom_test_blend",
                "name": "Custom Blend",
                "weights": {"af_heart": 0.6, "hf_alpha": 0.4},
            },
        )
        assert rb.status_code == 200
        assert rb.json()["voice"]["id"] == "custom_test_blend"

        # Cloning without consent must be rejected (403)
        wav = encode_wav_bytes(np.zeros(24000 * 3, dtype=np.float32), 24000)
        rc_fail = client.post(
            "/v1/voices/clone",
            data={
                "voice_id": "user_voice_1",
                "name": "User Voice",
                "consent_confirmed": "false",
                "consent_note": "none",
            },
            files={"audio_file": ("sample.wav", wav, "audio/wav")},
        )
        assert rc_fail.status_code == 403

        # Cloning with explicit consent succeeds
        rc_ok = client.post(
            "/v1/voices/clone",
            data={
                "voice_id": "user_voice_1",
                "name": "User Voice",
                "consent_confirmed": "true",
                "consent_note": "Self-recorded consented sample by user",
            },
            files={"audio_file": ("sample.wav", wav, "audio/wav")},
        )
        assert rc_ok.status_code == 200
        assert rc_ok.json()["voice"]["is_cloned"] is True

        # Delete custom voice
        rd = client.delete("/v1/voices/user_voice_1")
        assert rd.status_code == 200


def test_openai_compatible_stt_and_tts(tmp_path):
    cfg = load_config()
    cfg.models.cloned_voices_dir = str(tmp_path / "cloned")
    app = create_app(cfg, preload_models=False)

    with TestClient(app) as client:
        runtime = app.state.runtime
        runtime.stt.get = lambda profile=None: _FakeStt()

        def _fake_synth(text, voice_id=None, language="auto", speed=1.0):
            pcm = float32_to_pcm16_bytes(np.zeros(2400, dtype=np.float32))
            yield TtsChunk(
                audio_pcm16=pcm,
                sample_rate=24000,
                text_segment=text,
                segment_language="en",
                engine="kokoro",
                chunk_index=0,
                synthesis_ms=5.0,
            )

        runtime.tts.synthesize_stream = _fake_synth

        wav = encode_wav_bytes(np.zeros(16000, dtype=np.float32), 16000)
        r_stt = client.post(
            "/v1/audio/transcriptions",
            data={"model": "hinglish-balanced", "response_format": "json"},
            files={"file": ("input.wav", wav, "audio/wav")},
        )
        assert r_stt.status_code == 200
        assert r_stt.json()["text"] == "Hello yaar test transcript"

        r_tts = client.post(
            "/v1/audio/speech",
            json={"input": "Hello world", "voice": "hinglish_warm_female", "response_format": "wav"},
        )
        assert r_tts.status_code == 200
        assert r_tts.headers["content-type"].startswith("audio/wav")
        assert r_tts.content[:4] == b"RIFF"

# Kairo — Local Voice Intelligence Platform

A local-first, modular, production-minded real-time voice intelligence service for AI agents — engineered for **English**, **Hindi**, and **Hinglish** (code-switching) on CPU hardware (tested on ASUS Vivobook K5504VA, Intel Core i5-13500H, Fedora Linux).

## Capabilities

- **Streaming Speech-to-Text (`faster-whisper` CTranslate2 INT8)**:
  - `hinglish-balanced` (`faster-whisper-small` INT8)
  - `hinglish-swift` (`whisper-hindi2hinglish-swift-ct2` Apache-2.0)
  - `multilingual-accurate` (optional `whisper-large-v3-turbo-ct2`)
- **Expressive Bilingual Text-to-Speech**:
  - **Kokoro-82M ONNX** (`Apache-2.0`) with bilingual English/Hindi phonemizer routing and shared-space style blending for consistent Hinglish voice identity.
  - **Kyutai Pocket TTS** (`MIT`) for ultra-natural English prosody and local 5-second zero-shot voice cloning (with explicit consent guardrails).
- **Human-Like Turn Taking & Barge-In**:
  - **GTCRN Neural Denoiser** (`sherpa-onnx`) + **Silero VAD ONNX** (32ms frames) + **Pipecat Smart Turn v3.2** (`int8` ONNX) + Hinglish linguistic completeness check.
  - Immediate mid-utterance barge-in interruption without cutting off natural thinking pauses.
- **Reusable Multi-Project APIs & SDKs**:
  - OpenAI-compatible HTTP endpoints (`/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/models`)
  - Full-duplex streaming WebSocket (`/v1/realtime`, `/v1/tts/stream`)
  - Voice profile management (`/v1/voices`, `/v1/voices/blend`, `/v1/voices/clone`)
  - Typed Python SDK ([clients/python](clients/python/kairo_client/__init__.py)) and TypeScript/JS SDK ([clients/js](clients/js/src/index.ts))
  - Live CLI companion ([demo/voice_companion.py](demo/voice_companion.py)), standalone LLM agent bridge ([demo/agent_bridge.py](demo/agent_bridge.py)), and browser demo (`/demo`).

## Quick Start

```bash
# 1. Install isolated Python 3.12 environment & download local models (~890 MB)
bash scripts/setup.sh

# 2. Start the Kairo server
uv run kairo serve

# 3. Or launch the live mic/speaker companion directly (auto-starts Kairo server if needed)
uv run python demo/voice_companion.py --no-llm --no-barge-in
```

## Documentation

- [AI Agent Integration Instructions (AGENTS.md)](AGENTS.md)
- [Architecture & Protocol Design](docs/ARCHITECTURE.md)
- [External Agent Integration Guide (Python / JS / OpenAI SDK)](docs/INTEGRATION.md)
- [Models, Licenses & Configuration](docs/MODELS_AND_LICENSES.md)
- [Hardware Benchmark Results](docs/BENCHMARKS.md)

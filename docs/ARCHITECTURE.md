# Voice Intelligence Platform Architecture

## 1. Design Philosophy

The platform decouples **real-time audio intelligence** (denoising, VAD, turn-taking, streaming STT, bilingual TTS, voice profiles, and barge-in control) from **agent reasoning** (LLMs, memory, planning, and tools). Any Python, TypeScript/JavaScript, or OpenAI-compatible project can connect over HTTP or WebSocket without rebuilding audio infrastructure.

## 2. System Topology

```
External Client / AI Agent (Python, Node/TS, Browser, OpenAI SDK)
   │
   ├── HTTP REST (/v1/audio/transcriptions, /v1/audio/speech, /v1/voices/*, /v1/status)
   │
   └── Full-Duplex WebSocket (/v1/realtime)
          │
          ▼
   VoiceSession Orchestrator (src/voice_platform/session/manager.py)
     ├── Input Path:
     │     PCM16 16kHz -> GTCRN Neural Denoiser (sherpa-onnx)
     │                 -> Silero VAD ONNX (32ms frames)
     │                 -> Pre-speech Ring Buffer (200ms)
     │                 -> Streaming STT Partials (Faster-Whisper INT8, beam=1)
     │                 -> Smart Turn v3.2 INT8 ONNX + Hinglish Linguistic Heuristic
     │                 -> Final STT (Faster-Whisper INT8, beam=3) -> `stt.final` event
     │
     └── Output & Barge-In Path:
           Agent Text / Token Stream (`tts.token` / `tts.synthesize`)
                 -> StreamingSentenceBuffer (clause/sentence boundary splitter)
                 -> TtsRouter:
                      ├── Kokoro-82M ONNX (Apache-2.0) + Bilingual Hinglish Segmenter & Style Blending
                      └── Kyutai Pocket TTS (MIT) + Zero-Shot Consented Voice Cloning
                 -> PCM16 24kHz Audio Chunks (`tts.audio_chunk` / binary WS)
                 <- Instant Barge-In Gate (Silero high-confidence speech >= 160ms bumps generation_id)
```

## 3. Transport Evaluation (HTTP vs WebSocket vs WebRTC)

- **OpenAI-Compatible HTTP (`/v1/audio/transcriptions`, `/v1/audio/speech`)**:
  - Best for batch requests, drop-in compatibility with existing OpenAI Python/JS SDKs, LangChain, CrewAI, and OpenWebUI.
  - Supports chunked PCM streaming on `/v1/audio/speech` (`stream: true`).
- **Full-Duplex WebSocket (`/v1/realtime`, `/v1/tts/stream`)**:
  - Selected as the **primary real-time local transport** because it supports bidirectional binary PCM16 audio frames + JSON control events (`stt.partial`, `turn.incomplete_pause`, `stt.final`, `tts.interrupted`) over a single localhost TCP connection with sub-millisecond framing overhead and zero ICE/STUN/DTLS complexity.
- **WebRTC**:
  - Valuable when deploying over lossy WAN/cellular links or strict browser-to-cloud NAT traversal. On local machine/LAN agent architectures, WebRTC adds heavy native media dependencies (`aiortc`/libopus/ICE) without latency benefits over localhost WebSockets + browser `AudioContext` AEC (`echoCancellation: true`). If remote WAN browser clients are added later, a thin WebRTC gateway (e.g., LiveKit or Pion) can bridge directly into `WS /v1/realtime`.

## 4. Turn-Taking & Barge-In Design

1. **Pre-Speech Roll (200ms)**: Prevents clipping initial consonants when Silero VAD triggers.
2. **Two-Tier Endpointing**:
   - Acoustic pause detected by Silero VAD (`min_silence_ms: 340`).
   - Pipecat Smart Turn v3.2 (`int8` ONNX, ~8.7 MB) evaluates prosody/intonation on the trailing 8s audio window, combined with a Hinglish/English trailing connector detector (`aur`, `lekin`, `ki`, `toh`, `and`, `because`, `uh`, `um`).
   - If incomplete, emits `turn.incomplete_pause` and waits up to `max_incomplete_wait_ms` (`1550ms`) so users can pause to think without interruption.
3. **Barge-In**:
   - While state is `SPEAKING`, Silero VAD uses a stricter `barge_in_threshold` (`0.68`) and `barge_in_min_speech_ms` (`160ms`) to distinguish real interruptions from speaker bleed.
   - Triggering barge-in increments `tts_generation_id`, flushes queued TTS clauses, emits `tts.interrupted`, and carries the pre-roll speech directly into the next `LISTENING` turn.

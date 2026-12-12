# Integration Guide for External AI Agents & Projects

The Voice Platform runs on `http://127.0.0.1:8765` (configurable in `config/default.yaml`). Your external AI projects keep full ownership of LLM reasoning, tools, memory, and workflows.

## 1. Drop-in OpenAI Python / JS SDK Compatibility

Point any OpenAI-compatible client at `http://127.0.0.1:8765/v1`:

```python
import httpx

# Speech-to-Text
with open("sample.wav", "rb") as f:
    r = httpx.post(
        "http://127.0.0.1:8765/v1/audio/transcriptions",
        data={"model": "hinglish-balanced", "response_format": "verbose_json"},
        files={"file": ("sample.wav", f, "audio/wav")},
    )
print(r.json())

# Text-to-Speech (Hinglish / English / Hindi)
audio_wav = httpx.post(
    "http://127.0.0.1:8765/v1/audio/speech",
    json={
        "input": "Namaste! Aaj ka schedule ready hai.",
        "voice": "hinglish_warm_female",
        "response_format": "wav",
    },
).content
```

## 2. Connecting a Python Agent over Full-Duplex WebSocket

Import `VoicePlatformClient` from `clients/python`:

```python
import asyncio
from voice_platform_client import VoicePlatformClient

async def my_agent_reply(stt_event):
    user_text = stt_event["text"]
    # Call your own LLM, LangGraph, Ollama, or tool-calling agent here
    yield f"You said: {user_text}. "
    yield "Main is par abhi kaam kar raha hoon."

async def main():
    client = VoicePlatformClient("http://127.0.0.1:8765")
    async with client.realtime_session() as session:
        await session.update_session(language_mode="hinglish", voice="hinglish_warm_female")
        await session.run_agent_loop(
            on_user_utterance=my_agent_reply,
            on_audio_chunk=lambda pcm16: None,  # send to speaker/audio sink
        )

asyncio.run(main())
```

## 3. Connecting a TypeScript / Node.js Agent

Use `clients/js/src/index.ts` (works natively on Node 22+ and modern browsers):

```ts
import { VoicePlatformClient } from "./clients/js/src/index.js";

const voice = new VoicePlatformClient("http://127.0.0.1:8765");
const session = voice.connectRealtime({
  onEvent: (ev) => {
    if (ev.type === "stt.final") {
      // Forward ev.data.text to your JS/TS agent, then stream tokens back:
      session.sendToken("Got it! ", false);
      session.sendToken("Let me handle that right away.", true);
    }
  },
  onAudioChunk: (pcm16) => {
    // Play 24kHz mono signed 16-bit PCM
  },
});
await session.ready;
session.updateSession({ language_mode: "hinglish", voice: "hinglish_warm_female" });
```

## 4. WebSocket Protocol Summary (`WS /v1/realtime`)

- **Client -> Server**:
  - Binary frames: raw 16kHz mono signed 16-bit PCM audio.
  - `{"type": "session.update", "data": {...}}`
  - `{"type": "audio.commit"}`
  - `{"type": "tts.synthesize", "data": {"text": "...", "final": true}}`
  - `{"type": "tts.token", "data": {"delta": "...", "final": false}}`
  - `{"type": "tts.cancel", "data": {"reason": "user_barge_in"}}`
- **Server -> Client**:
  - `session.created`, `session.updated`
  - `vad.speech_start`, `vad.speech_end`
  - `stt.partial`, `turn.incomplete_pause`, `turn.complete`, `stt.final`
  - `tts.started`, `tts.chunk_meta` + binary PCM16 frame (24kHz mono), `tts.interrupted`, `tts.completed`

## 5. Voice Profiles, Blending & Consented Cloning

- List voices: `GET /v1/voices`
- Blend Kokoro voices into a custom Hinglish persona: `POST /v1/voices/blend`
- Clone a custom English voice from a 5–15s WAV sample (requires `consent_confirmed=true` and `consent_note`): `POST /v1/voices/clone`

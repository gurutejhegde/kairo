# Kairo — AI Agent Integration & Architecture Instructions

> **Purpose:** This file is a deterministic specification for AI coding agents integrating **Kairo** (a local-first STT, TTS, VAD, turn-taking, and barge-in voice engine) into external projects (e.g., Python agents, TypeScript/Node apps, or browser UIs).

---

## 1. Core Architectural Contract

1. **Kairo is strictly the voice I/O layer** (denoising, VAD, turn-taking, STT, TTS, pause/resume, barge-in). It does **not** run your reasoning LLM, memory, or tools.
2. **External projects own reasoning & UI**. Your app receives `stt.final` (and optional `stt.partial`) events from Kairo, runs your own LLM/agent logic, and streams text/tokens back to Kairo for speech synthesis.
3. **Default local address**: `http://127.0.0.1:8765` (WebSocket: `ws://127.0.0.1:8765`).
4. **Start Kairo server** (from the repo root):
   ```bash
   uv run kairo serve
   ```
5. **Dual route mounting**: Every endpoint is mounted at **both** `/v1/...` and unversioned `/...` (e.g., `/v1/health` and `/health`, `/v1/realtime` and `/realtime`).

---

## 2. Audio Format Invariants (CRITICAL — Do Not Mismatch)

| Direction | Sample Rate | Channels | Encoding |
| :--- | :--- | :--- | :--- |
| **Client → Kairo (Mic / Input)** | `16000 Hz` | `1` (mono) | Signed 16-bit little-endian PCM (`s16le` / `int16`) in `512`-sample (`32 ms`, `1024`-byte) frames |
| **Kairo → Client (TTS Streaming)** | `24000 Hz` | `1` (mono) | Signed 16-bit little-endian PCM (`s16le` / `int16`) binary WebSocket frames |
| **HTTP `/v1/audio/speech`** | `24000 Hz` | `1` (mono) | `"wav"` (default), `"pcm"` (`s16le`), `"flac"`, or `"ogg"` |

---

## 3. HTTP REST Endpoints

### System & Health
- `GET /health` (or `/v1/health`) → `{"status": "ok", "api_version": "v1", "active_sessions": 0}`
- `GET /status` (or `/v1/status`) → loaded models, audio backends, TTS/STT status, RAM/CPU metrics
- `GET /metrics` (or `/v1/metrics`) → latency windows & counts

### Voices
- `GET /voices` (or `/v1/voices`) → `{"voices": [...], "default_voice": "en_british_emma"}`
- `POST /voices/blend` → create custom blended Kokoro voice
- `POST /voices/clone` → multipart form (`voice_id`, `name`, `consent_confirmed=true`, `consent_note`, `audio_file`)
- `DELETE /voices/{voice_id}`

### OpenAI-Compatible STT & TTS
- `GET /models` (or `/v1/models`)
- `POST /audio/transcriptions` (or `/v1/audio/transcriptions`):
  - Multipart form: `file` (WAV/FLAC/OGG), `model` (`hinglish-balanced` | `hinglish-swift` | `multilingual-accurate`), `language` (`en` | `hi` | omit for auto), `response_format` (`json` | `text` | `verbose_json`), `denoise` (`true` | `false`).
- `POST /audio/speech` (or `/v1/audio/speech`):
  - JSON body:
    ```json
    {
      "model": "tts-1",
      "input": "Hello! Aaj ka schedule ready hai.",
      "voice": "en_british_emma",
      "response_format": "wav",
      "speed": 1.0,
      "language": "auto",
      "stream": false
    }
    ```
  - When `"stream": true`, returns chunked `audio/pcm` (`24000 Hz`, mono, `s16le`) split clause-by-clause for low first-audio latency.

---

## 4. Full-Duplex Real-Time WebSocket Protocol (`WS /v1/realtime` or `/realtime`)

### Client → Server Messages

1. **Binary frames**: raw `16000 Hz` mono `int16` PCM audio from microphone.
2. **Session configuration** (`session.update`):
   ```json
   {
     "type": "session.update",
     "data": {
       "stt_profile": "hinglish-balanced",
       "language_mode": "hinglish",
       "voice": "en_british_emma",
       "speed": 1.0,
       "denoiser_enabled": true,
       "smart_turn_enabled": true,
       "barge_in_enabled": true,
       "audio_output_encoding": "binary_pcm16"
     }
   }
   ```
   - `language_mode`: `"hinglish"` | `"auto"` | `"en"` | `"hi"`
   - `audio_output_encoding`: `"binary_pcm16"` (default, sends binary WebSocket frames) or `"base64_pcm16"` (sends `tts.audio_chunk` JSON events)
3. **Speak full text** (`tts.synthesize` — auto-splits large text into small clauses):
   ```json
   {
     "type": "tts.synthesize",
     "data": {
       "text": "Long multi-sentence response...",
       "final": true,
       "replace": true
     }
   }
   ```
   > **ALWAYS set `"replace": true` when triggered by a Play button or new turn**, so Kairo cancels any prior queued speech instead of stacking utterances.
4. **Stream LLM tokens incrementally** (`tts.token`):
   ```json
   {"type": "tts.token", "data": {"delta": "Hello! ", "final": false}}
   {"type": "tts.token", "data": {"delta": "", "final": true}}
   ```
5. **Playback control (Pause / Resume / Stop)**:
   - Pause mid-speech: `{"type": "tts.pause"}`
   - Resume from exact point: `{"type": "tts.resume"}`
   - Toggle pause: `{"type": "tts.toggle_pause"}`
   - Stop / Interrupt immediately: `{"type": "tts.cancel", "data": {"reason": "user_stop"}}`
6. **Manual STT commit** (push-to-talk): `{"type": "audio.commit"}`

### Server → Client Messages

- `session.created`, `session.updated`
- `vad.speech_start`, `vad.speech_end`
- `stt.partial` → `{"data": {"turn_id": 1, "text": "...", "language": "en", "inference_ms": 140}}` (live transcript while user talks)
- `turn.incomplete_pause` → user paused mid-thought (Smart Turn waiting)
- `turn.complete`
- `stt.final` → `{"data": {"turn_id": 1, "text": "...", "language": "en", "inference_ms": 650, "rtf": 0.11}}`
- `tts.started` → `{"data": {"generation_id": 1, "voice": "..."}}`
- `tts.chunk_meta` followed immediately by **binary PCM16 `24000 Hz` frame** (when `audio_output_encoding="binary_pcm16"`)
- `tts.paused` / `tts.resumed`
- `tts.interrupted` → `{"data": {"reason": "...", "generation_id": 2}}`
- `tts.completed` → `{"data": {"generation_id": 1}}`
- `error` → `{"data": {"stage": "...", "message": "..."}}`

---

## 5. Mandatory Client Implementation Rules (Preventing Bugs)

AI agents integrating Kairo into UI/audio apps **MUST** follow all 5 rules:

1. **Single WebSocket & Single Audio Player**: Never create a new `WebSocket` or `AudioContext` on every Play click. Keep one session + one `AudioContext` and reuse it.
2. **Always Clear Playback Queue on `tts.started` and `tts.interrupted`**:
   - Stop all active `AudioBufferSourceNode`s and reset `nextPlayTime = audioCtx.currentTime`.
   - Ignoring this causes old and new audio to play **simultaneously** or repeat.
3. **Always Pass `replace: true` on `tts.synthesize` for Play Actions**:
   - Prevents Kairo from appending new text behind an unfinished utterance.
4. **Pair Server + Client Pause/Resume**:
   - Pause: send `{"type": "tts.pause"}` **AND** call `audioCtx.suspend()`.
   - Resume: call `audioCtx.resume()` **AND** send `{"type": "tts.resume"}`.
   - This stops already-buffered local audio immediately while halting remaining server synthesis until resumed.
5. **Do Not Echo Mic Into Speakers**:
   - Route `ScriptProcessorNode` / `AudioWorkletNode` to a `GainNode` with `gain.value = 0` before `audioCtx.destination`, or don't connect output audio back to capture.

---

## 6. Available Voices & STT Profiles

### STT Profiles
- `hinglish-balanced` (default): `faster-whisper-small` INT8 (`cpu_threads=4`, best English + mixed Hindi/Hinglish accuracy)
- `hinglish-swift`: `whisper-hindi2hinglish-swift-ct2` INT8 (8–12× real-time Romanized Hinglish; also used automatically for live `stt.partial` streaming)
- `multilingual-accurate`: `faster-whisper-large-v3-turbo-ct2` (optional; install via `uv run python scripts/download_models.py --with-turbo`)

### Voices (`config/voices.json`)
- **Hinglish (2 voices)**: `hinglish_warm_female` (*Aanya*), `hinglish_calm_male` (*Kabir*)
- **English Female (8 voices)**: `en_british_emma` (*Emma*, **default**), `en_heart_female` (flagship), `en_expressive_bella`, `en_nicole_female`, `en_sarah_female`, `en_sky_female`, `en_aoede_female`, `en_british_alice`
- **English Male (2 voices)**: `en_deep_fenrir`, `en_british_george`
- **Heavy GPU Optional (RTX 3050 6GB+ CUDA)**: `gpu_chatterbox_aria`, `gpu_qwen3_ryan`

---

## 7. Ready-to-Use Reference Code

### Browser / TypeScript Integration (`clients/js/src/index.ts`)
```ts
import { KairoClient } from "./clients/js/src/index.js";

const kairo = new KairoClient("http://127.0.0.1:8765");
const audioCtx = new AudioContext();
let nextPlayTime = 0;
let activeSources: AudioBufferSourceNode[] = [];

function clearAudio() {
  for (const s of activeSources) { try { s.stop(); } catch {} }
  activeSources = [];
  nextPlayTime = audioCtx.currentTime;
}

function playPcm24k(buf: ArrayBuffer) {
  const i16 = new Int16Array(buf);
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768.0;
  const audioBuf = audioCtx.createBuffer(1, f32.length, 24000);
  audioBuf.copyToChannel(f32, 0);
  const src = audioCtx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(audioCtx.destination);
  const now = audioCtx.currentTime;
  if (nextPlayTime < now) nextPlayTime = now + 0.02;
  src.start(nextPlayTime);
  nextPlayTime += audioBuf.duration;
  activeSources.push(src);
}

const session = kairo.connectRealtime({
  onAudioChunk: (pcm16) => playPcm24k(pcm16),
  onEvent: (ev) => {
    if (ev.type === "tts.started" || ev.type === "tts.interrupted") clearAudio();
    if (ev.type === "tts.paused") audioCtx.suspend();
    if (ev.type === "tts.resumed") audioCtx.resume();
    if (ev.type === "stt.partial") { /* update live draft UI */ }
    if (ev.type === "stt.final") { /* send ev.data.text to your agent */ }
  },
});
await session.ready;
session.updateSession({ voice: "en_heart_female", language_mode: "hinglish" });

// Play (replaces any active speech):
session.speak("Hello! How can I help you?", true, true);
// Pause / Resume / Stop:
session.pause();
session.resume();
session.interrupt("user_stop");
```

### Python Integration (`clients/python/kairo_client/__init__.py`)
```python
from kairo_client import KairoClient

client = KairoClient("http://127.0.0.1:8765")
async with client.realtime_session() as session:
    await session.update_session(voice="en_british_emma", language_mode="hinglish")
    await session.speak("Namaste! Main ready hoon.", final=True, replace=True)
```

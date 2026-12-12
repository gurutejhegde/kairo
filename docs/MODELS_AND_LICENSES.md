# Models, Licenses & Configuration Reference

All models run locally on CPU (`i5-13500H`) with zero mandatory external cloud APIs.

## 1. Model Inventory & Licensing

| Component | Model / Artifact | Format & Precision | License | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| Noise Suppression | `k2-fsa/sherpa-onnx` GTCRN (`gtcrn_simple.onnx`) | ONNX FP32 (~0.5 MB) | MIT | Real-time speech enhancement & fan/room noise removal |
| Acoustic VAD | `snakers4/silero-vad` (`silero_vad.onnx`) | ONNX (~2.2 MB) | MIT | 32ms frame voice activity & barge-in gating |
| Semantic Turn Detection | `pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx`) | ONNX INT8 (~8.7 MB) | BSD-2-Clause | Prosodic end-of-turn prediction (English + Hindi) |
| STT (Hinglish Balanced) | `Systran/faster-whisper-small` | CTranslate2 INT8 (~250 MB) | MIT | English, Hindi & Hinglish transcription |
| STT (Hinglish Swift) | `MSpider3/whisper-hindi2hinglish-swift-ct2` (derived from `Oriserve/Whisper-Hindi2Hinglish-Swift`) | CTranslate2 INT8 (~80–144 MB) | Apache-2.0 | Fast Romanized Hinglish code-switched transcription |
| STT (Accurate Optional) | `deepdml/faster-whisper-large-v3-turbo-ct2` | CTranslate2 INT8 (~800 MB) | MIT | High-accuracy multilingual fallback (`--with-turbo`) |
| TTS (Bilingual / Hinglish) | `thewh1teagle/kokoro-onnx` (`kokoro-v1.0.onnx` + `voices-v1.0.bin`) | ONNX (~337 MB) | Apache-2.0 | Natural, fast English + Hindi + blended Hinglish TTS |
| TTS (Expressive EN + Cloning) | `kyutai/pocket-tts` | PyTorch CPU (~230 MB) | MIT | Expressive English companion + 5s zero-shot voice cloning |

## 2. Consent & Ethical Voice Cloning Policy

- Voice cloning via `POST /v1/voices/clone` is disabled unless `consent_confirmed=true` and a `consent_note` attesting speaker authorization are explicitly provided.
- Cloned voice audio samples and metadata are persisted locally under `data/cloned_voices/` and are never uploaded externally.
- If `kyutai/pocket-tts` gated voice-cloning weights require Hugging Face authentication in your environment, run `hf auth login` (or fall back automatically to `b6369a24-without-voice-cloning` for preset Pocket TTS voices).

## 3. Configuration Overrides

Edit `config/default.yaml` or override any setting via environment variables using `VOICE_PLATFORM_<SECTION>__<KEY>`:

```bash
export VOICE_PLATFORM_SERVICE__PORT=8765
export VOICE_PLATFORM_STT__DEFAULT_PROFILE=hinglish-balanced
export VOICE_PLATFORM_TTS__DEFAULT_VOICE=hinglish_warm_female
```

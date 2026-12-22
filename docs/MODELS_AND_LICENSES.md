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
| TTS (Bilingual / Hinglish & EN) | `thewh1teagle/kokoro-onnx` (`kokoro-v1.0.onnx` + `voices-v1.0.bin`) | ONNX (~337 MB) | Apache-2.0 | 2 Hinglish voices (`hinglish_warm_female`, `hinglish_calm_male`) + 8 English female (`en_british_emma` default) + 2 English male |
| TTS (Optional Cloning) | `kyutai/pocket-tts` | PyTorch CPU (~230 MB) | MIT | Optional 5s voice cloning backend (preset voices removed from `config/voices.json`) |
| TTS (Heavy GPU Optional) | `ResembleAI/chatterbox-turbo` (350M) & `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | CUDA FP16 (4–6 GB VRAM, e.g. RTX 3050 6GB) | MIT / Apache-2.0 | 2 studio-grade GPU voices (`gpu_chatterbox_aria`, `gpu_qwen3_ryan`; install separately in a CUDA environment) |

## 2. Consent & Ethical Voice Cloning Policy

- Voice cloning via `POST /v1/voices/clone` is disabled unless `consent_confirmed=true` and a `consent_note` attesting speaker authorization are explicitly provided.
- Cloned voice audio samples and metadata are persisted locally under `data/cloned_voices/` and are never uploaded externally.
- If `kyutai/pocket-tts` gated voice-cloning weights require Hugging Face authentication in your environment, run `hf auth login` (or fall back automatically to `b6369a24-without-voice-cloning` for preset Pocket TTS voices).

## 3. Configuration Overrides

Edit `config/default.yaml` or override any setting via environment variables using `KAIRO_<SECTION>__<KEY>`:

```bash
export KAIRO_SERVICE__PORT=8765
export KAIRO_STT__DEFAULT_PROFILE=hinglish-balanced
export KAIRO_TTS__DEFAULT_VOICE=en_british_emma
```

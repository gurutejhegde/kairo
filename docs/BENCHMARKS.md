# Kairo Actual Hardware Benchmark Results

Measured directly on the target machine (no estimated or extrapolated numbers):

- **Machine**: ASUS Vivobook K5504VA, Fedora Linux 45 (`6.x/7.3.8-300.fc45.x86_64`)
- **CPU**: 13th Gen Intel Core i5-13500H (12 physical cores: 4P + 8E, 16 logical threads)
- **Memory**: 15.24 GiB RAM
- **Runtime**: Python 3.12.16, CPU-only PyTorch 2.15.0+cpu, ONNX Runtime 1.32.0, CTranslate2 4.9.2 (`int8`)

## 1. Audio Frontend, VAD & Semantic Turn Detection

| Component | Model | Measured Latency | RTF |
| :--- | :--- | :--- | :--- |
| Neural Speech Denoiser | `gtcrn_simple.onnx` (`sherpa-onnx`) | 210.95 ms (on 6.08 s clip) | **0.0347** (~28.8x RT) |
| Acoustic VAD | `silero_vad.onnx` (v5) | **0.084 ms** per 32 ms frame | ~0.0026 |
| Semantic End-of-Turn | `smart-turn-v3.2-cpu.onnx` (`int8`) | **87.09 ms** per pause check | — |

## 2. Text-to-Speech (TTS) Performance

| Engine & Voice | Test Case | Audio Duration | TTFA | Total Time | RTF |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `kokoro-82m-onnx` (`hinglish_warm_female`) | English conversational | 6.08 s | **328.1 ms** | 1562.6 ms | **0.2570** (~3.9x RT) |
| `kokoro-82m-onnx` (`hinglish_warm_female`) | Hindi Devanagari | 5.53 s | **352.0 ms** | 1475.9 ms | **0.2671** (~3.7x RT) |
| `kokoro-82m-onnx` (`hinglish_warm_female`) | Hinglish mixed (Devanagari + EN) | 8.41 s | **354.1 ms** | 2958.1 ms | **0.3519** (~2.8x RT) |
| `kokoro-82m-onnx` (`hinglish_warm_female`) | Hinglish Romanized | 7.42 s | **368.6 ms** | 2599.6 ms | **0.3502** (~2.9x RT) |
| `pocket-tts` (`pocket_alba_en`, quantized int8) | English conversational | 4.96 s | **62.0 ms** | 691.0 ms | **0.1393** (~7.2x RT) |

*Optimization impact*: Adding clause-level segmentation before Kokoro phonemization reduced single-sentence Kokoro TTFA from **1576.1 ms** down to **328.1 ms** (a 4.8x reduction in first-audio latency).

## 3. Speech-to-Text (STT) Performance (`cpu_threads=4` P-Core Tuned)

### Thread-Count Tuning (`faster-whisper-small` INT8, 4.8s English audio)

| `cpu_threads` | Inference Time | RTF | Notes |
| :--- | :--- | :--- | :--- |
| **4** | **1792.7 ms** | **0.373** | Optimal: stays within the 4 P-cores |
| 6 | 3281.1 ms | 0.684 | Spills onto slower E-cores |
| 8 | 3011.8 ms | 0.627 | Hybrid core contention |
| 12 | 2973.1 ms | 0.619 | Higher thread overhead |

### Profile Comparison (Round-Trip on Synthesized Test Clips, `cpu_threads=4`)

| Profile | Case | Audio Dur | Inference | RTF | Output / Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `hinglish-swift` (`whisper-hindi2hinglish-swift-ct2`) | English | 6.08 s | **647.85 ms** | **0.1066** | Clean English |
| `hinglish-swift` | Hindi Devanagari | 5.53 s | **684.44 ms** | **0.1239** | Natural Romanized Hindi (`Namaste, aaj ka mausam kaaphi achchha hai...`) |
| `hinglish-swift` | Hinglish mixed | 8.41 s | **702.10 ms** | **0.0835** | Romanized Hinglish (`Yaar aaj ki mering, chaar baje, shift kar dete hain...`) |
| `hinglish-swift` | Hinglish Romanized | 7.42 s | **637.01 ms** | **0.0858** | Romanized Hinglish (`Hey, can you check? Mera calendar for Friday. Subah 10 m...`) |
| `hinglish-balanced` (`faster-whisper-small` int8) | English | 6.08 s | **1780.76 ms** | **0.2929** | Highest English accuracy (`wer=0.118` vs input text) |
| `hinglish-balanced` | Hindi Devanagari | 5.53 s | **2325.95 ms** | **0.4210** | Devanagari output (`language=hi`) |
| `hinglish-balanced` | Hinglish mixed | 8.41 s | **2358.35 ms** | **0.2806** | Mixed Devanagari + English (`because server deployment...`) |
| `hinglish-balanced` | Hinglish Romanized | 7.42 s | **2087.26 ms** | **0.2811** | Mixed English + Romanized Hinglish |

## 4. Memory & Disk Footprint

- **Disk footprint**: `.venv` = **1.5 GiB**, `models/` = **890 MiB** (+ ~250 MiB Pocket TTS HF cache) = **~2.64 GiB total**.
- **Active RAM (RSS)**:
  - Typical single-profile session (`hinglish-balanced` + `hinglish-swift` + Kokoro + VAD + Denoiser + Smart Turn): **989.1 MB -> 1240.5 MB** across 6 consecutive full-duplex turns.
  - All engines loaded simultaneously (including Pocket TTS): **2361.2 MB**.

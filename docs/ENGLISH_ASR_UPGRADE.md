# English ASR Accuracy Upgrade & Evaluation

This document records the audit, implemented improvements, measured hardware benchmarks, ASR engine trade-offs, and remaining limitations for Kairo's English speech recognition pipeline.

## 1. Audit Findings (Bottlenecks Fixed)

1. **Hinglish-biased defaults:** `stt.default_profile` defaulted to `hinglish-balanced` (`default_language: null`, Hinglish `initial_prompt`), and `VoiceSession.language_mode` defaulted to `hinglish`. Auto language ID added ~670 ms overhead per utterance on CPU and biased decoding away from English punctuation/spelling.
2. **Hardcoded `hinglish-swift` live partials:** `VoiceSession._maybe_emit_partial()` always switched to `hinglish-swift` (a Hindi/Hinglish fine-tune) whenever downloaded, degrading English partials and feeding inaccurate text into Smart Turn's linguistic check.
3. **Missing word timestamps & confidence metadata:** `FasterWhisperEngine` did not enable `word_timestamps=True` or expose `compression_ratio`, word probabilities, uncertain words, or clarification signals.
4. **Rigid decoding parameters:** Fixed `temperature=0.0`, no fallback ladder, no `hotwords` support, no trailing silence padding (`pad_end_ms`), and `beam_size_final=3`.
5. **Unconditional 32 ms chunk-by-chunk denoising:** Running `OfflineSpeechDenoiser` (GTCRN) on disconnected 32 ms frames before Silero VAD added overhead and altered what VAD sees.
6. **Tight pause tolerance:** `min_silence_ms: 380` and `soft_wait_ms: 420` risked cutting off natural English mid-sentence pauses.

## 2. Changes Implemented

- **English-first profiles (all Hinglish profiles preserved)** in `config/default.yaml`:
  - `english-balanced` (new default): uses local `faster-whisper-small` INT8 with `default_language: "en"`, clean English punctuation prompt, `beam_size_final: 5`, `temperature_fallback: [0.0, 0.2, 0.4]`, `word_timestamps: true`, `pad_end_ms: 250`.
  - `english-turbo`: optional `deepdml/faster-whisper-large-v3-turbo-ct2` with `default_language: "en"` (download with `uv run python scripts/download_models.py --with-turbo`).
- **Word-level timestamps & uncertainty metadata** (`src/kairo/core/types.py`, `src/kairo/stt/whisper_engine.py`):
  - Added `TranscriptWord(word, start_s, end_s, probability)` and `compression_ratio` on `TranscriptSegment`.
  - Extended `TranscriptionResult` with backward-compatible fields: `raw_text`, `refined_text`, `uncertain_words`, `avg_word_probability`, `needs_clarification`, `refinement_applied`, `refinement_notes`.
- **Optional conservative refinement layer** (`src/kairo/stt/refiner.py`):
  - Always preserves `raw_text`.
  - Performs strictly non-semantic cleanup (leading artifacts, whitespace, punctuation spacing) and optional case canonicalization of user-supplied `vocabulary`/`hotwords`.
  - Flags `uncertain_words` (default probability `< 0.55`) and `needs_clarification` (low segment `avg_logprob` or high uncertain-word ratio).
  - Includes a strict token-preservation guard (`_is_safe_llm_edit`) for any optional LLM refiner callback so hallucinated rewrites are rejected.
- **Configurable denoising mode** (`audio.denoiser.mode: "utterance" | "chunk" | "off"`):
  - Default `"utterance"` passes DC-removed audio to Silero VAD and runs GTCRN once on the VAD-segmented utterance.
- **Partial profile fix:** `hinglish-swift` is only used for live partials when `language_mode == "hinglish"`.
- **More generous English pause tolerance:** `min_silence_ms: 480`, `pre_speech_pad_ms: 256`, `soft_wait_ms: 460`, `max_incomplete_wait_ms: 1650`.
- **OpenAI-compatible & session controls:** `hotwords` and `word_timestamps` added to `POST /audio/transcriptions` and `SessionConfigUpdate` (plus `denoise_mode` and `refine_transcript`).

## 3. Measured Hardware Benchmarks (i5-13500H CPU, 15 GiB RAM)

Run command:
```bash
uv run --no-sync python benchmarks/eval_asr.py
```

Source: **synthetic multi-voice Kokoro proxy** (6 clips: US/UK female & male, clean, technical jargon, fast speech `1.22x`, long sentence with pauses, `10 dB` colored noise, quiet far-field). **Do not treat synthetic TTS proxy WER as equivalent to real human-accent WER.**

| Configuration | Avg WER | Avg CER | Avg Total Latency | Avg RTF |
| :--- | ---: | ---: | ---: | ---: |
| `baseline_hinglish_balanced_raw` (`lang=null`, beam=3, temp=0.0) | 8.89% | 3.10% | 1962.0 ms | 0.281 |
| `english_balanced_raw_agc` (`lang=en`, beam=5, word_ts=true) | 8.89% | 3.10% | **1290.2 ms** | **0.186** |
| `english_balanced_gtcrn_utterance` (`lang=en`, beam=5, word_ts=true) | 8.76% | 3.07% | 1707.4 ms | 0.209 |
| `english_balanced_gtcrn_chunk` (`lang=en`, beam=5, word_ts=true) | 5.82% | 2.66% | 1903.2 ms | 0.218 |

Key observations from per-sample inspection (`benchmarks/asr_eval_results.json`):
- **Speed win:** Pinning `language="en"` cut latency by **34%** (`1962 ms → 1290 ms`) even while enabling `beam_size=5` and `word_timestamps=True`.
- **Noise trade-off:** On `uk_noisy_10db`, GTCRN fixed `"temperature scheduled"` → `"temperature schedule"` (WER `5.56% → 0.00%`). On clean `uk_male_long_pause`, GTCRN introduced `"denoised"` → `"denoiced"` (WER `0.00% → 4.76%`). Keep `denoiser.mode` configurable based on your room.
- **Uncertainty detection worked:** `uncertain_words` flagged `["scheduled"]` (the exact wrong word on the raw noisy clip) and `["SQL"]` (where `"PostgreSQL"` became `"PostGur SQL"`).
- **Technical terms:** Most remaining WER in `uk_clean_tech` came from brand/acronym spellings (`FastAPI`, `PostgreSQL`, `ONNX`). Pass domain terms via `stt.hotwords` / `stt.refiner.vocabulary`.
- **Chunk vs utterance variance:** The lower `gtcrn_chunk` average WER came from a single sample (`uk_clean_tech`) spelling `PostgreSQL`/`Quantization` differently; whole-utterance denoising was ~100 ms faster to preprocess (`251–366 ms` vs `322–558 ms`).

### Evaluating on Real Human Recordings

Create a manifest based on `benchmarks/manifest.example.json` and run:
```bash
uv run --no-sync python benchmarks/eval_asr.py --manifest path/to/your_manifest.json
```

## 4. ASR Engine Evaluation (for ASUS Vivobook i5-13500H, CPU-only)

| Engine | Params / Disk | CPU Suitability | English Accuracy | License | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `faster-whisper-small` INT8 (installed) | 244M / ~464 MB | Excellent (RTF ~0.19) | Good | MIT | Current default (`english-balanced`) |
| `faster-whisper-large-v3-turbo-ct2` INT8 | 809M / ~800 MB | Moderate (heavier RAM/CPU) | Very good | MIT | Pre-configured as `english-turbo` (`--with-turbo`) |
| `faster-whisper-large-v3` INT8 | 1.55B / ~1.6 GB | Slow on CPU | Best Whisper | MIT | Better suited for GPU |
| NVIDIA NeMo / Parakeet-TDT-0.6B | 600M / large deps | Good via ONNX/GPU, heavy NeMo stack | Very strong EN | CC-BY-4.0 / Apache | Not installed to avoid heavy NeMo/CUDA dependency bloat |

## 5. Remaining Limitations

- No manually verified **real human** accent dataset is bundled yet; the included benchmark uses Kokoro TTS voices as a reproducible proxy.
- `english-turbo` (`faster-whisper-large-v3-turbo-ct2`) is configured but **not downloaded** yet (~800 MB).
- No local LLM is currently installed/pulled in Ollama, so the optional LLM refinement hook is implemented as a guarded interface only (rule-based refinement + uncertainty scoring run locally with zero LLM dependency).

#!/usr/bin/env python3
"""Reproducible, resumable, parallel model downloader for the local Kairo."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("download_models")

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

DIRECT_FILES = [
    (
        "Silero VAD ONNX (MIT)",
        "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        MODELS / "vad" / "silero_vad.onnx",
    ),
    (
        "GTCRN Speech Denoiser ONNX (MIT)",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx",
        MODELS / "gtcrn" / "gtcrn_simple.onnx",
    ),
    (
        "Kokoro v1.0 ONNX (Apache-2.0)",
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
        MODELS / "tts" / "kokoro" / "kokoro-v1.0.onnx",
    ),
    (
        "Kokoro v1.0 Voices (Apache-2.0)",
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
        MODELS / "tts" / "kokoro" / "voices-v1.0.bin",
    ),
]


def download_url(label: str, url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 1024:
        return f"[skip] {label} already present"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("[fetch] %s -> %s", label, dest)
    subprocess.run(
        [
            "curl",
            "-fL",
            "--retry",
            "10",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "20",
            "-C",
            "-",
            "-sS",
            "-o",
            str(tmp),
            url,
        ],
        check=True,
    )
    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    return f"[done] {label} ({size_mb:.2f} MB)"


def download_smart_turn() -> str:
    smart_turn_dest = MODELS / "smart_turn" / "smart-turn-v3.2-cpu.onnx"
    if smart_turn_dest.exists():
        return "[skip] Smart Turn v3.2 already present"
    smart_turn_dest.parent.mkdir(parents=True, exist_ok=True)
    cached = hf_hub_download(
        repo_id="pipecat-ai/smart-turn-v3",
        filename="smart-turn-v3.2-cpu.onnx",
        local_dir=str(smart_turn_dest.parent),
    )
    return f"[done] Smart Turn v3.2 -> {cached}"


def download_hf_repo(label: str, repo_id: str, dest: Path) -> str:
    if (dest / "model.bin").exists():
        return f"[skip] {label} already present"
    logger.info("[fetch] %s (%s)", label, repo_id)
    snapshot_download(repo_id=repo_id, local_dir=str(dest))
    return f"[done] {label}"


def prewarm_pocket() -> str:
    from pocket_tts import TTSModel

    logger.info("[fetch] Pre-warming Kyutai Pocket TTS weights & preset voices (MIT)")
    model = TTSModel.load_model(language="english", sampler_decode_steps=1, quantize=True)
    for preset in ("alba", "eve", "cosette", "jane", "marius", "george", "rafael"):
        model.get_state_for_audio_prompt(preset)
    return "[done] Pocket TTS model & 7 English presets cached"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local Kairo voice platform models.")
    parser.add_argument(
        "--with-turbo",
        action="store_true",
        help="Also download faster-whisper-large-v3-turbo (~800 MB) for accuracy benchmarking.",
    )
    parser.add_argument(
        "--with-pocket",
        action="store_true",
        help="Pre-warm Kyutai Pocket TTS weights (MIT, ~230 MB).",
    )
    args = parser.parse_args()

    tasks = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for label, url, dest in DIRECT_FILES:
            tasks.append(pool.submit(download_url, label, url, dest))
        tasks.append(pool.submit(download_smart_turn))
        tasks.append(
            pool.submit(
                download_hf_repo,
                "faster-whisper-small (MIT)",
                "Systran/faster-whisper-small",
                MODELS / "stt" / "faster-whisper-small",
            )
        )
        tasks.append(
            pool.submit(
                download_hf_repo,
                "whisper-hindi2hinglish-swift-ct2 (Apache-2.0)",
                "MSpider3/whisper-hindi2hinglish-swift-ct2",
                MODELS / "stt" / "whisper-hindi2hinglish-swift-ct2",
            )
        )
        if args.with_turbo:
            tasks.append(
                pool.submit(
                    download_hf_repo,
                    "faster-whisper-large-v3-turbo-ct2 (MIT)",
                    "deepdml/faster-whisper-large-v3-turbo-ct2",
                    MODELS / "stt" / "faster-whisper-large-v3-turbo-ct2",
                )
            )
        if args.with_pocket:
            tasks.append(pool.submit(prewarm_pocket))

        failed = False
        for fut in as_completed(tasks):
            try:
                logger.info(fut.result())
            except Exception as exc:
                failed = True
                logger.error("Download task failed: %s", exc)

    if failed:
        return 1
    logger.info("All requested models are ready under %s", MODELS)
    return 0


if __name__ == "__main__":
    sys.exit(main())

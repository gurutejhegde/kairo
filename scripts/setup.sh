#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Checking uv & Python 3.12"
command -v uv >/dev/null 2>&1 || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
command -v espeak-ng >/dev/null 2>&1 || echo "Warning: espeak-ng not found; Kokoro Hindi phonemizer may need espeak-ng."

echo "==> Installing isolated Python 3.12 environment (CPU-only PyTorch)"
uv sync --extra dev --python 3.12

echo "==> Downloading local voice models (Silero VAD, GTCRN, Smart Turn v3.2, Kokoro-82M, Faster-Whisper)"
.venv/bin/python scripts/download_models.py "$@"

echo "==> Verifying installation"
.venv/bin/voice-platform doctor

echo ""
echo "Setup complete! Start the service with:"
echo "  .venv/bin/voice-platform serve"

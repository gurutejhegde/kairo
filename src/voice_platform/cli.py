"""CLI entrypoint for the Voice Intelligence Platform."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import uvicorn

from voice_platform.config import load_config


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    host = args.host or cfg.service.host
    port = args.port or cfg.service.port
    from voice_platform.api.app import create_app

    app = create_app(cfg, preload_models=not args.no_preload)
    uvicorn.run(app, host=host, port=port, log_level=cfg.service.log_level.lower())
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    checks = {
        "python": sys.version.split()[0],
        "espeak_ng": shutil.which("espeak-ng"),
        "ffmpeg": shutil.which("ffmpeg"),
        "ollama": shutil.which("ollama"),
        "silero_vad_exists": cfg.resolve_path(cfg.vad.silero.model_path).exists(),
        "smart_turn_exists": cfg.resolve_path(cfg.vad.smart_turn.model_path).exists(),
        "gtcrn_exists": cfg.resolve_path(cfg.audio.denoiser.model_path).exists(),
        "kokoro_model_exists": cfg.resolve_path(cfg.tts.kokoro.model_path).exists(),
        "kokoro_voices_exists": cfg.resolve_path(cfg.tts.kokoro.voices_path).exists(),
        "stt_profiles": {
            name: {
                "downloaded": (cfg.resolve_path(p.local_dir) / "model.bin").exists(),
                "path": str(cfg.resolve_path(p.local_dir)),
            }
            for name, p in cfg.stt.profiles.items()
        },
    }
    print(json.dumps(checks, indent=2))
    return 0


def cmd_voices(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from voice_platform.tts.router import VoiceRegistry

    reg = VoiceRegistry(
        registry_path=cfg.resolve_path(cfg.models.voices_registry),
        cloned_dir=cfg.resolve_path(cfg.models.cloned_voices_dir),
    )
    for vp in reg.list_voices():
        print(f"{vp.id:24s} | {vp.engine:10s} | {','.join(vp.languages):16s} | {vp.name}")
    return 0


def cmd_speak(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from voice_platform.audio.dsp import encode_wav_bytes, pcm16_bytes_to_float32
    from voice_platform.tts.router import TtsRouter

    router = TtsRouter(cfg)
    chunks = list(
        router.synthesize_stream(
            args.text,
            voice_id=args.voice,
            language=args.language,
            speed=args.speed,
        )
    )
    if not chunks:
        print("No audio generated.", file=sys.stderr)
        return 1
    pcm = b"".join(c.audio_pcm16 for c in chunks)
    wav_bytes = encode_wav_bytes(pcm16_bytes_to_float32(pcm), chunks[0].sample_rate)
    out = Path(args.output)
    out.write_bytes(wav_bytes)
    print(f"Wrote {out} ({len(wav_bytes)} bytes, {len(chunks)} chunks)")
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from voice_platform.audio.dsp import decode_audio_bytes
    from voice_platform.stt.router import SttRouter

    audio, _ = decode_audio_bytes(Path(args.audio_file).read_bytes(), target_sr=16000)
    router = SttRouter(cfg)
    res = router.get(args.profile).transcribe(audio, language=args.language)
    print(json.dumps(res.model_dump(), indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="voice-platform", description="Local Voice Intelligence Platform")
    parser.add_argument("--config", default=None, help="Optional YAML config override")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start HTTP + WebSocket voice platform server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--no-preload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_doc = sub.add_parser("doctor", help="Check system dependencies and downloaded models")
    p_doc.set_defaults(func=cmd_doctor)

    p_voices = sub.add_parser("voices", help="List configured voice profiles")
    p_voices.set_defaults(func=cmd_voices)

    p_speak = sub.add_parser("speak", help="Synthesize text to a WAV file")
    p_speak.add_argument("text")
    p_speak.add_argument("-o", "--output", default="out.wav")
    p_speak.add_argument("-v", "--voice", default=None)
    p_speak.add_argument("-l", "--language", default="auto")
    p_speak.add_argument("-s", "--speed", type=float, default=1.0)
    p_speak.set_defaults(func=cmd_speak)

    p_stt = sub.add_parser("transcribe", help="Transcribe an audio file")
    p_stt.add_argument("audio_file")
    p_stt.add_argument("-p", "--profile", default=None)
    p_stt.add_argument("-l", "--language", default=None)
    p_stt.set_defaults(func=cmd_transcribe)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

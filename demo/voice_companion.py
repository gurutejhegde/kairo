#!/usr/bin/env python3
"""Live full-duplex microphone + speaker demonstration client using PortAudio (sounddevice).

Supports natural turn-taking, streaming STT partials, live TTS playback, and automatic barge-in!
Connects to either Ollama/OpenAI-compatible LLM or built-in local conversational echo/assistant mode.
"""

from __future__ import annotations

import argparse
import asyncio
import queue
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

import sounddevice as sd
import uvicorn

from kairo.audio.dsp import float32_to_pcm16_bytes, pcm16_bytes_to_float32, resample_audio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients" / "python"))

from kairo_client import KairoClient

from demo.agent_bridge import OpenAICompatAgent


class SpeakerPlayer:
    """Thread-safe interruptible PCM16 speaker playback queue with automatic rate matching."""

    def __init__(self, input_rate: int = 24000, output_device: int | None = None) -> None:
        self.input_rate = input_rate
        self.output_rate = input_rate
        try:
            sd.check_output_settings(device=output_device, samplerate=input_rate, channels=1, dtype="int16")
        except sd.PortAudioError:
            dev_info = sd.query_devices(device=output_device, kind="output")
            self.output_rate = int(dev_info["default_samplerate"])
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.RawOutputStream(
            device=output_device,
            samplerate=self.output_rate,
            channels=1,
            dtype="int16",
            blocksize=2048,
            callback=self._callback,
        )

    def _callback(self, outdata, frames, time_info, status) -> None:
        n_bytes = frames * 2
        with self._lock:
            if len(self._buf) >= n_bytes:
                outdata[:] = self._buf[:n_bytes]
                del self._buf[:n_bytes]
            elif self._buf:
                avail = len(self._buf)
                outdata[:avail] = self._buf
                outdata[avail:] = b"\x00" * (n_bytes - avail)
                self._buf.clear()
            else:
                outdata[:] = b"\x00" * n_bytes

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()

    def enqueue(self, pcm16: bytes) -> None:
        if self.output_rate != self.input_rate and pcm16:
            f32 = pcm16_bytes_to_float32(pcm16)
            pcm16 = float32_to_pcm16_bytes(resample_audio(f32, self.input_rate, self.output_rate))
        with self._lock:
            self._buf.extend(pcm16)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


async def _ensure_server(voice_url: str, auto_serve: bool) -> tuple[uvicorn.Server | None, threading.Thread | None]:
    client = KairoClient(voice_url)
    try:
        await client.health()
        return None, None
    except Exception:
        if not auto_serve:
            raise
    parsed = urlparse(voice_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8765
    if host not in ("127.0.0.1", "localhost"):
        raise ConnectionError(f"Cannot auto-start remote server {voice_url}")

    print(f"Voice server not running at {voice_url}; starting embedded server...")
    from kairo.api.app import create_app
    from kairo.config import load_config

    app = create_app(load_config(), preload_models=True)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(120):
        try:
            await client.health()
            return server, thread
        except Exception:
            await asyncio.sleep(0.1)
    raise TimeoutError(f"Embedded voice server failed to become healthy at {voice_url}")


async def run_companion(
    voice_url: str,
    voice_id: str,
    stt_profile: str,
    language_mode: str,
    llm_url: str | None,
    llm_model: str,
    barge_in: bool = True,
    auto_serve: bool = True,
) -> None:
    embedded_server, embedded_thread = await _ensure_server(voice_url, auto_serve=auto_serve)
    client = KairoClient(voice_url)
    player = SpeakerPlayer(input_rate=24000)
    player.start()
    in_dev = sd.query_devices(kind="input")
    out_dev = sd.query_devices(kind="output")
    print(f"Audio In : {in_dev['name']} (16kHz)")
    print(f"Audio Out: {out_dev['name']} ({player.output_rate}Hz)")

    agent = OpenAICompatAgent(llm_url, llm_model) if llm_url else None
    mic_queue: queue.Queue[bytes] = queue.Queue(maxsize=64)
    loop = asyncio.get_running_loop()

    def mic_callback(indata, frames, time_info, status) -> None:
        pcm = bytes(indata)
        try:
            mic_queue.put_nowait(pcm)
        except queue.Full:
            pass

    mic_stream = sd.RawInputStream(
        samplerate=16000,
        channels=1,
        dtype="int16",
        blocksize=512,  # 32ms frame matching Silero VAD
        callback=mic_callback,
    )
    mic_stream.start()

    try:
        async with client.realtime_session() as session:
            print(f"Connected to {voice_url} | voice={voice_id} | stt={stt_profile} | lang={language_mode}")
            print("Speak naturally! Interrupt anytime while the assistant is speaking. Ctrl+C to exit.\n")
            await session.update_session(
                voice=voice_id,
                stt_profile=stt_profile,
                language_mode=language_mode,
                barge_in_enabled=barge_in,
            )

            async def _pump_mic() -> None:
                while True:
                    pcm = await loop.run_in_executor(None, mic_queue.get)
                    await session.send_pcm16(pcm)

            async def _handle_utterance(stt_data: dict):
                text = stt_data.get("text", "").strip()
                lang = stt_data.get("language", "?")
                ms = stt_data.get("inference_ms", 0)
                print(f"\n[You | {lang} | {ms}ms]: {text}")
                if agent is not None:
                    print("[Assistant]: ", end="", flush=True)
                    try:
                        async for tok in agent.stream_reply(text):
                            print(tok, end="", flush=True)
                            yield tok
                        print()
                        return
                    except Exception as exc:
                        print(f"\n[LLM unavailable ({exc}); using built-in response]")
                reply = f"Maine suna aapne kaha: {text}. How can I help you next?"
                print(f"[Assistant]: {reply}")
                yield reply

            pump_task = asyncio.create_task(_pump_mic())
            try:
                active_reply: asyncio.Task[None] | None = None

                async def _drive(stt_data: dict) -> None:
                    try:
                        async for tok in _handle_utterance(stt_data):
                            await session.send_token(tok, final=False)
                        await session.send_token("", final=True)
                    except asyncio.CancelledError:
                        await session.interrupt("barge_in")

                async for item in session.events():
                    if isinstance(item, bytes):
                        player.enqueue(item)
                        continue
                    ev_type = item.get("type")
                    data = item.get("data", {})
                    if ev_type == "stt.partial":
                        print(f"\r\033[K[You (live)]: {data.get('text', '')}", end="", flush=True)
                    elif ev_type == "turn.incomplete_pause":
                        print(f"\n[smart-turn: waiting ({data.get('reason')})]", flush=True)
                    elif ev_type == "tts.interrupted":
                        player.clear()
                        if active_reply and not active_reply.done():
                            active_reply.cancel()
                        print("\n[barge-in detected: playback stopped]")
                    elif ev_type == "stt.final" and data.get("text", "").strip():
                        if active_reply and not active_reply.done():
                            active_reply.cancel()
                        active_reply = asyncio.create_task(_drive(data))
            finally:
                pump_task.cancel()
    finally:
        mic_stream.stop()
        mic_stream.close()
        player.stop()
        if embedded_server is not None:
            embedded_server.should_exit = True
        if embedded_thread is not None:
            embedded_thread.join(timeout=3.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live full-duplex voice companion demo")
    parser.add_argument("--voice-url", default="http://127.0.0.1:8765")
    parser.add_argument("--voice", default="en_british_emma")
    parser.add_argument("--stt-profile", default="hinglish-balanced")
    parser.add_argument("--lang", default="hinglish", choices=["auto", "en", "hi", "hinglish"])
    parser.add_argument("--llm-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--llm-model", default="qwen2.5:1.5b")
    parser.add_argument("--no-llm", action="store_true", help="Run without external LLM (echo companion)")
    parser.add_argument("--no-barge-in", action="store_true", help="Disable acoustic barge-in (useful on open laptop speakers without headphones)")
    parser.add_argument("--no-auto-serve", action="store_true", help="Fail instead of starting an embedded local server when --voice-url is not running")
    args = parser.parse_args()

    try:
        asyncio.run(
            run_companion(
                voice_url=args.voice_url,
                voice_id=args.voice,
                stt_profile=args.stt_profile,
                language_mode=args.lang,
                llm_url=None if args.no_llm else args.llm_url,
                llm_model=args.llm_model,
                barge_in=not args.no_barge_in,
                auto_serve=not args.no_auto_serve,
            )
        )
    except KeyboardInterrupt:
        print("\nStopped.")
    except (ConnectionRefusedError, OSError) as exc:
        print(f"Could not connect to {args.voice_url} ({exc}). Start the server first with: uv run kairo serve", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

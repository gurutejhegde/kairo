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

import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients" / "python"))

from voice_platform_client import VoicePlatformClient

from demo.agent_bridge import OpenAICompatAgent


class SpeakerPlayer:
    """Thread-safe interruptible 24kHz PCM16 speaker playback queue."""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.RawOutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=1024,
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
        with self._lock:
            self._buf.extend(pcm16)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


async def run_companion(
    voice_url: str,
    voice_id: str,
    stt_profile: str,
    language_mode: str,
    llm_url: str | None,
    llm_model: str,
) -> None:
    client = VoicePlatformClient(voice_url)
    player = SpeakerPlayer(sample_rate=24000)
    player.start()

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
    print(f"Connected to {voice_url} | voice={voice_id} | stt={stt_profile} | lang={language_mode}")
    print("Speak naturally! Interrupt anytime while the assistant is speaking. Ctrl+C to exit.\n")

    try:
        async with client.realtime_session() as session:
            await session.update_session(
                voice=voice_id,
                stt_profile=stt_profile,
                language_mode=language_mode,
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
                        print(f"\r[listening...]: {data.get('text', '')}", end="", flush=True)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Live full-duplex voice companion demo")
    parser.add_argument("--voice-url", default="http://127.0.0.1:8765")
    parser.add_argument("--voice", default="hinglish_warm_female")
    parser.add_argument("--stt-profile", default="hinglish-balanced")
    parser.add_argument("--lang", default="hinglish", choices=["auto", "en", "hi", "hinglish"])
    parser.add_argument("--llm-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--llm-model", default="qwen2.5:1.5b")
    parser.add_argument("--no-llm", action="store_true", help="Run without external LLM (echo companion)")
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
            )
        )
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

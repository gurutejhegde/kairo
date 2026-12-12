#!/usr/bin/env python3
"""Independent agent bridge demo connecting Voice Platform WS to Ollama or any OpenAI-compatible LLM.

Demonstrates strict decoupling: the voice platform handles audio/VAD/SmartTurn/STT/TTS/barge-in,
while this standalone script handles LLM reasoning, conversation history, and streaming tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clients" / "python"))
from voice_platform_client import VoicePlatformClient

SYSTEM_PROMPT = (
    "You are a warm, intelligent voice companion speaking naturally with the user. "
    "Respond concisely in 1 to 3 conversational sentences without markdown formatting, "
    "bullet lists, or code blocks. Match the user's language naturally: if they speak Hinglish, "
    "respond in friendly Hinglish or English as appropriate."
)


class OpenAICompatAgent:
    """Connects to local Ollama (/v1/chat/completions) or any OpenAI-compatible agent endpoint."""

    def __init__(self, endpoint: str, model: str, api_key: str = "local") -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.history: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    async def stream_reply(self, user_text: str) -> AsyncIterator[str]:
        self.history.append({"role": "user", "content": user_text})
        # Keep conversation window bounded
        if len(self.history) > 17:
            self.history = [self.history[0]] + self.history[-16:]

        payload = {
            "model": self.model,
            "messages": self.history,
            "stream": True,
            "temperature": 0.6,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        full_reply: list[str] = []
        async with httpx.AsyncClient(timeout=60.0) as client, client.stream(
            "POST", f"{self.endpoint}/chat/completions", json=payload, headers=headers
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                chunk_str = line[6:].strip()
                if chunk_str == "[DONE]":
                    break
                data = json.loads(chunk_str)
                delta = data["choices"][0]["delta"].get("content", "")
                if delta:
                    full_reply.append(delta)
                    yield delta

        self.history.append({"role": "assistant", "content": "".join(full_reply)})


async def run_text_turn_demo(voice_url: str, llm_url: str, model: str, text: str) -> None:
    """Quick smoke test sending a user prompt through an external LLM -> Voice Platform streaming TTS."""
    client = VoicePlatformClient(voice_url)
    agent = OpenAICompatAgent(llm_url, model)
    async with client.realtime_session() as session:
        async def _recv():
            audio_bytes = 0
            async for item in session.events():
                if isinstance(item, bytes):
                    audio_bytes += len(item)
                elif item.get("type") == "tts.completed":
                    print(f"[voice] TTS completed ({audio_bytes} bytes PCM16)")
                    break

        recv_task = asyncio.create_task(_recv())
        print(f"[user] {text}")
        print("[agent] ", end="", flush=True)
        async for tok in agent.stream_reply(text):
            print(tok, end="", flush=True)
            await session.send_token(tok, final=False)
        await session.send_token("", final=True)
        print()
        await recv_task


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone external LLM agent bridge for Voice Platform")
    parser.add_argument("--voice-url", default="http://127.0.0.1:8765")
    parser.add_argument("--llm-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--model", default="qwen2.5:1.5b")
    parser.add_argument("--text", default="Hello! Aaj ka weather kaisa lag raha hai, quick check karein?")
    args = parser.parse_args()
    asyncio.run(run_text_turn_demo(args.voice_url, args.llm_url, args.model, args.text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

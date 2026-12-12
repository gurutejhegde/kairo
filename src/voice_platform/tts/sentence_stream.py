"""Incremental sentence/clause chunker for streaming LLM token outputs into TTS."""

from __future__ import annotations

import re

_CLAUSE_SPLIT_RE = re.compile(r"([.?!।\n]+|[;:]\s+|,\s+)")


class StreamingSentenceBuffer:
    """Accumulates LLM text tokens and flushes natural prosodic clauses for low-latency TTS."""

    def __init__(self, min_clause_chars: int = 24, max_clause_chars: int = 160) -> None:
        self.min_clause_chars = min_clause_chars
        self.max_clause_chars = max_clause_chars
        self._buffer: str = ""

    def push(self, token: str) -> list[str]:
        """Push a token/delta and return zero or more speakable clauses ready for TTS."""
        if not token:
            return []
        self._buffer += token
        ready: list[str] = []

        while True:
            emitted = self._try_pop_clause()
            if emitted is None:
                break
            ready.append(emitted)

        return ready

    def _try_pop_clause(self) -> str | None:
        buf = self._buffer
        if not buf.strip():
            return None

        # Prefer hard sentence endings (. ? ! । \n)
        for match in re.finditer(r"[.?!।\n]+(?:\s+|$)", buf):
            end_idx = match.end()
            candidate = buf[:end_idx].strip()
            # Avoid splitting decimals like "3.5" or abbreviations like "Mr."
            if buf[match.start()] == "." and match.start() > 0:
                prev_char = buf[match.start() - 1]
                next_char = buf[end_idx] if end_idx < len(buf) else ""
                if prev_char.isdigit() and next_char.isdigit():
                    continue
            if len(candidate) >= 6:
                self._buffer = buf[end_idx:]
                return candidate

        # If buffer grew long, split on comma/semicolon/colon or whitespace boundary
        if len(buf) >= self.max_clause_chars:
            for match in re.finditer(r"[,;:]\s+", buf):
                if match.end() >= self.min_clause_chars:
                    candidate = buf[: match.end()].strip()
                    self._buffer = buf[match.end() :]
                    return candidate
            split_at = buf.rfind(" ", self.min_clause_chars, self.max_clause_chars)
            if split_at == -1:
                split_at = self.max_clause_chars
            candidate = buf[:split_at].strip()
            self._buffer = buf[split_at:].lstrip()
            if candidate:
                return candidate

        return None

    def flush(self) -> list[str]:
        """Flush any remaining buffered text when the LLM stream completes."""
        rem = self._buffer.strip()
        self._buffer = ""
        return [rem] if rem else []

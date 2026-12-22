"""Incremental sentence/clause chunker for low-latency streaming TTS."""

from __future__ import annotations

import re


class StreamingSentenceBuffer:
    """Accumulates text or LLM token deltas and flushes prosodic clauses.

    Uses a tighter budget on the very first emitted clause (`first_clause_max_chars`)
    so long paragraphs start speaking quickly, then uses `max_clause_chars` for smoother prosody.
    """

    def __init__(
        self,
        min_clause_chars: int = 18,
        max_clause_chars: int = 110,
        first_clause_max_chars: int | None = None,
    ) -> None:
        self.min_clause_chars = min_clause_chars
        self.max_clause_chars = max_clause_chars
        self.first_clause_max_chars = (
            first_clause_max_chars if first_clause_max_chars is not None else min(65, max_clause_chars)
        )
        self._buffer: str = ""
        self._emitted_count: int = 0

    def _current_max_chars(self) -> int:
        return self.first_clause_max_chars if self._emitted_count == 0 else self.max_clause_chars

    def push(self, token: str) -> list[str]:
        """Push text or a token delta and return zero or more speakable clauses."""
        if not token:
            return []
        self._buffer += token
        ready: list[str] = []

        while True:
            emitted = self._try_pop_clause()
            if emitted is None:
                break
            self._emitted_count += 1
            ready.append(emitted)

        return ready

    def _try_pop_clause(self) -> str | None:
        buf = self._buffer
        if not buf.strip():
            return None

        max_chars = self._current_max_chars()
        # Prefer hard sentence endings (. ? ! । \n) when within the current chunk budget.
        for match in re.finditer(r"[.?!।\n]+(?:\s+|$)", buf):
            end_idx = match.end()
            candidate = buf[:end_idx].strip()
            # Avoid splitting decimals like "3.5"
            if buf[match.start()] == "." and match.start() > 0:
                prev_char = buf[match.start() - 1]
                next_char = buf[end_idx] if end_idx < len(buf) else ""
                if prev_char.isdigit() and next_char.isdigit():
                    continue
            if 6 <= len(candidate) <= max_chars + 25:
                self._buffer = buf[end_idx:]
                return candidate
            break

        # For the very first clause of a long paragraph, also split eagerly on comma/dash/semicolon
        # so audio playback begins rapidly without waiting for a full long sentence.
        if self._emitted_count == 0 and len(buf) >= self.min_clause_chars:
            for match in re.finditer(r"[,;:—–]\s+", buf):
                if self.min_clause_chars <= match.end() <= max_chars + 15:
                    candidate = buf[: match.end()].strip()
                    self._buffer = buf[match.end() :]
                    return candidate

        if len(buf) >= max_chars:
            for match in re.finditer(r"[,;:—–]\s+", buf):
                if match.end() >= self.min_clause_chars:
                    candidate = buf[: match.end()].strip()
                    self._buffer = buf[match.end() :]
                    return candidate
            split_at = buf.rfind(" ", self.min_clause_chars, max_chars)
            if split_at == -1:
                split_at = max_chars
            candidate = buf[:split_at].strip()
            self._buffer = buf[split_at:].lstrip()
            if candidate:
                return candidate

        return None

    def flush(self) -> list[str]:
        """Flush any remaining buffered text and reset first-clause state."""
        rem = self._buffer.strip()
        self._buffer = ""
        self._emitted_count = 0
        return [rem] if rem else []

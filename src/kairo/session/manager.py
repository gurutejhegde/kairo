"""Full-duplex streaming voice session orchestrator with VAD, Smart Turn, STT, TTS, and barge-in."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from kairo.audio.denoiser import SpeechDenoiser
from kairo.audio.dsp import normalize_speech_rms, pcm16_bytes_to_float32, resample_audio, rms_energy
from kairo.config import PlatformConfig
from kairo.core.metrics import PlatformMetrics
from kairo.core.state_machine import TurnStateMachine
from kairo.core.types import (
    ConversationState,
    LanguageMode,
    SessionConfigUpdate,
)
from kairo.stt.router import SttRouter
from kairo.tts.router import TtsRouter
from kairo.tts.sentence_stream import StreamingSentenceBuffer
from kairo.vad.silero import SileroVadProcessor
from kairo.vad.smart_turn import SmartTurnDetector

logger = logging.getLogger(__name__)

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]
AudioCallback = Callable[[bytes, dict[str, Any]], Awaitable[None]]


def _call_transcribe(
    engine: Any,
    audio_16k: np.ndarray,
    language: str | None,
    prompt: str | None,
    beam_size: int,
    word_timestamps: bool | None = None,
    hotwords: list[str] | None = None,
    refine: bool = True,
):
    """Call STTEngine.transcribe with extended kwargs while staying compatible with minimal mocks."""
    try:
        return engine.transcribe(
            audio_16k,
            language,
            prompt,
            beam_size,
            word_timestamps=word_timestamps,
            hotwords=hotwords,
            refine=refine,
        )
    except TypeError:
        return engine.transcribe(audio_16k, language, prompt, beam_size)


class PlatformRuntime:
    """Shared long-lived runtime holding loaded models, routers, and metrics."""

    def __init__(self, cfg: PlatformConfig) -> None:
        self.cfg = cfg
        self.metrics = PlatformMetrics()
        self.denoiser = SpeechDenoiser(
            model_path=cfg.resolve_path(cfg.audio.denoiser.model_path),
            enabled=cfg.audio.denoiser.enabled,
            num_threads=cfg.audio.denoiser.num_threads,
        )
        self.vad = SileroVadProcessor(
            model_path=cfg.resolve_path(cfg.vad.silero.model_path),
            sample_rate=cfg.audio.input_sample_rate,
        )
        self.smart_turn = SmartTurnDetector(
            model_path=cfg.resolve_path(cfg.vad.smart_turn.model_path),
            enabled=cfg.vad.smart_turn.enabled,
            complete_threshold=cfg.vad.smart_turn.complete_threshold,
            num_threads=cfg.vad.smart_turn.num_threads,
        )
        self.stt = SttRouter(cfg)
        self.tts = TtsRouter(cfg)
        self.sessions: dict[str, VoiceSession] = {}

    def preload(self) -> None:
        self.stt.preload_default()
        self.tts.preload_default()

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "service": {
                "api_version": self.cfg.service.api_version,
                "host": self.cfg.service.host,
                "port": self.cfg.service.port,
            },
            "audio": {
                "input_sample_rate": self.cfg.audio.input_sample_rate,
                "output_sample_rate": self.cfg.audio.output_sample_rate,
                "denoiser_backend": self.denoiser.backend_name,
                "vad_backend": self.vad.backend_name,
                "smart_turn_backend": self.smart_turn.backend_name,
            },
            "stt": self.stt.list_profiles(),
            "tts": self.tts.info(),
            "metrics": self.metrics.snapshot(),
        }


class VoiceSession:
    """Per-connection real-time voice interaction session."""

    FRAME_SAMPLES = 512  # 32ms @ 16kHz

    def __init__(
        self,
        runtime: PlatformRuntime,
        on_event: EventCallback,
        on_audio: AudioCallback,
        session_id: str | None = None,
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())[:12]
        self.runtime = runtime
        self.cfg = runtime.cfg
        self._on_event = on_event
        self._on_audio = on_audio

        self.vad = runtime.vad.clone()
        self.sm = TurnStateMachine()

        # Mutable per-session settings
        self.stt_profile: str = self.cfg.stt.default_profile
        self.language_mode: LanguageMode = LanguageMode(self.cfg.stt.default_language_mode)
        self.voice: str = self.cfg.tts.default_voice
        self.speed: float = 1.0
        self.denoiser_enabled: bool = self.cfg.audio.denoiser.enabled
        self.denoise_mode: str = self.cfg.audio.denoiser.mode
        self.smart_turn_enabled: bool = self.cfg.vad.smart_turn.enabled
        self.barge_in_enabled: bool = True
        self.audio_output_encoding: str = "binary_pcm16"
        self.initial_prompt: str | None = None
        self.hotwords: list[str] | None = None
        self.word_timestamps: bool | None = None
        self.refine_transcript: bool = self.cfg.stt.refiner.enabled

        self._seq = 0
        self._pcm_remainder = np.zeros(0, dtype=np.float32)
        pre_frames = max(1, self.cfg.vad.silero.pre_speech_pad_ms // 32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_frames)
        self._utterance_frames: list[np.ndarray] = []
        self._speech_ms = 0.0
        self._onset_speech_ms = 0.0
        self._silence_ms = 0.0
        self._barge_in_speech_ms = 0.0
        self._last_partial_at = 0.0
        self._last_partial_text = ""
        self._partial_inflight = False
        self._incomplete_notified = False
        self._ms_since_tts_finished = 10_000.0

        self._tts_queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        self._tts_not_paused = asyncio.Event()
        self._tts_not_paused.set()
        self._tts_worker_task: asyncio.Task[None] | None = None
        self._sentence_buffer = StreamingSentenceBuffer(
            min_clause_chars=18,
            max_clause_chars=self.cfg.tts.streaming_chunk_chars,
            first_clause_max_chars=self.cfg.tts.first_clause_max_chars,
        )
        self._closed = False

    async def start(self) -> None:
        self.runtime.metrics.session_opened()
        self.runtime.sessions[self.session_id] = self
        self._tts_worker_task = asyncio.create_task(self._tts_loop())
        await self._emit(
            "session.created",
            {
                "stt_profile": self.stt_profile,
                "language_mode": self.language_mode.value,
                "voice": self.voice,
                "input_sample_rate": self.cfg.audio.input_sample_rate,
                "output_sample_rate": self.cfg.audio.output_sample_rate,
            },
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.sm.interrupt("session_closed")
        if self._tts_worker_task is not None:
            self._tts_worker_task.cancel()
            try:
                await self._tts_worker_task
            except asyncio.CancelledError:
                pass
        self.runtime.sessions.pop(self.session_id, None)
        self.runtime.metrics.session_closed()

    async def _emit(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        if self._closed:
            return
        self._seq += 1
        payload = {
            "type": event_type,
            "session_id": self.session_id,
            "seq": self._seq,
            "ts_ms": int(time.time() * 1000),
            "data": data or {},
        }
        await self._on_event(payload)

    def update_config(self, upd: SessionConfigUpdate) -> dict[str, Any]:
        if upd.stt_profile is not None:
            self.runtime.stt.get(upd.stt_profile)
            self.stt_profile = upd.stt_profile
        if upd.language_mode is not None:
            self.language_mode = upd.language_mode
        if upd.voice is not None:
            self.runtime.tts.resolve_voice(upd.voice)
            self.voice = upd.voice
        if upd.speed is not None:
            self.speed = max(0.5, min(2.0, upd.speed))
        if upd.denoiser_enabled is not None:
            self.denoiser_enabled = upd.denoiser_enabled
        if upd.denoise_mode is not None:
            self.denoise_mode = upd.denoise_mode
        if upd.smart_turn_enabled is not None:
            self.smart_turn_enabled = upd.smart_turn_enabled
        if upd.barge_in_enabled is not None:
            self.barge_in_enabled = upd.barge_in_enabled
        if upd.audio_output_encoding is not None:
            self.audio_output_encoding = upd.audio_output_encoding
        if upd.initial_prompt is not None:
            self.initial_prompt = upd.initial_prompt
        if upd.hotwords is not None:
            self.hotwords = upd.hotwords
        if upd.word_timestamps is not None:
            self.word_timestamps = upd.word_timestamps
        if upd.refine_transcript is not None:
            self.refine_transcript = upd.refine_transcript
        return {
            "stt_profile": self.stt_profile,
            "language_mode": self.language_mode.value,
            "voice": self.voice,
            "speed": self.speed,
            "denoiser_enabled": self.denoiser_enabled,
            "denoise_mode": self.denoise_mode,
            "smart_turn_enabled": self.smart_turn_enabled,
            "barge_in_enabled": self.barge_in_enabled,
            "audio_output_encoding": self.audio_output_encoding,
        }

    async def push_pcm16(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> None:
        """Ingest raw PCM16 mono audio bytes, denoise, run VAD/SmartTurn/STT, and handle barge-in."""
        if not pcm16_bytes or self._closed:
            return
        samples = pcm16_bytes_to_float32(pcm16_bytes)
        if sample_rate != self.cfg.audio.input_sample_rate:
            samples = resample_audio(samples, sample_rate, self.cfg.audio.input_sample_rate)

        if (
            self.denoiser_enabled
            and self.denoise_mode == "chunk"
            and self.runtime.denoiser.backend_name != "passthrough"
        ):
            samples, denoise_ms = await asyncio.to_thread(
                self.runtime.denoiser.process, samples, self.cfg.audio.input_sample_rate
            )
            if denoise_ms > 0:
                self.runtime.metrics.record_denoiser(denoise_ms)

        combined = np.concatenate([self._pcm_remainder, samples]) if self._pcm_remainder.size else samples
        offset = 0
        while offset + self.FRAME_SAMPLES <= combined.size:
            frame = combined[offset : offset + self.FRAME_SAMPLES]
            offset += self.FRAME_SAMPLES
            await self._process_frame(frame)
        self._pcm_remainder = combined[offset:].copy()

    async def _process_frame(self, frame: np.ndarray) -> None:
        prob = self.vad.speech_probability(frame)
        vad_cfg = self.cfg.vad.silero
        in_post_tts_grace = self._ms_since_tts_finished < self.cfg.audio.echo_guard.post_tts_grace_ms
        self._ms_since_tts_finished += 32.0

        frame_rms = rms_energy(frame)
        # Barge-in detection while assistant is speaking
        if self.sm.state == ConversationState.SPEAKING:
            self._pre_roll.append(frame)
            if self.barge_in_enabled and prob >= vad_cfg.barge_in_threshold and frame_rms >= vad_cfg.min_rms_energy:
                self._barge_in_speech_ms += 32.0
                if self._barge_in_speech_ms >= vad_cfg.barge_in_min_speech_ms:
                    await self.interrupt(reason="barge_in")
                    # Seed listening state with pre-roll speech so first syllables aren't lost
                    self.sm.start_listening("barge_in_speech")
                    self._utterance_frames = list(self._pre_roll)
                    self._speech_ms = self._barge_in_speech_ms
                    self._onset_speech_ms = 0.0
                    self._silence_ms = 0.0
                    self._barge_in_speech_ms = 0.0
                    self._incomplete_notified = False
                    await self._emit("vad.speech_start", {"turn_id": self.sm.turn_id, "barge_in": True})
            else:
                self._barge_in_speech_ms = max(0.0, self._barge_in_speech_ms - 16.0)
            return

        if in_post_tts_grace and self.cfg.audio.echo_guard.enabled:
            prob *= self.cfg.audio.echo_guard.ducking_attenuation

        # Require both Silero VAD probability AND minimum RMS energy floor to ignore quiet room noise/hum.
        is_speech = prob >= vad_cfg.speech_threshold and frame_rms >= vad_cfg.min_rms_energy

        if self.sm.state in (ConversationState.IDLE, ConversationState.INTERRUPTED, ConversationState.THINKING):
            self._pre_roll.append(frame)
            if is_speech:
                self._onset_speech_ms += 32.0
                if self._onset_speech_ms >= vad_cfg.speech_onset_ms:
                    self.sm.start_listening("speech_start")
                    self._utterance_frames = list(self._pre_roll)
                    self._speech_ms = self._onset_speech_ms
                    self._onset_speech_ms = 0.0
                    self._silence_ms = 0.0
                    self._last_partial_text = ""
                    self._last_partial_at = time.monotonic()
                    self._incomplete_notified = False
                    await self._emit("vad.speech_start", {"turn_id": self.sm.turn_id, "prob": round(prob, 3)})
            else:
                self._onset_speech_ms = max(0.0, self._onset_speech_ms - 16.0)
            return

        # LISTENING or WAIT_TURN_COMPLETE
        self._utterance_frames.append(frame)
        if is_speech:
            if self.sm.state == ConversationState.WAIT_TURN_COMPLETE:
                self.sm.start_listening("resumed_speech")
                self._incomplete_notified = False
            self._speech_ms += 32.0
            self._silence_ms = 0.0
            await self._maybe_emit_partial()
            return

        # Non-speech frame while listening
        self._silence_ms += 32.0
        if self._silence_ms < vad_cfg.min_silence_ms:
            return

        # Ignore tiny coughs / mic taps below min_speech_ms
        if self._speech_ms < vad_cfg.min_speech_ms:
            self._reset_utterance()
            self.sm.reset_idle("short_noise_ignored")
            return

        if self.sm.state == ConversationState.LISTENING:
            self.sm.await_turn_completion("pause_detected")
            await self._emit("vad.speech_end", {"turn_id": self.sm.turn_id, "speech_ms": round(self._speech_ms, 1)})

        audio_all = np.concatenate(self._utterance_frames)
        if self.smart_turn_enabled:
            pred = await asyncio.to_thread(
                self.runtime.smart_turn.predict,
                audio_all,
                self._silence_ms,
                self._last_partial_text,
                self.cfg.vad.smart_turn.soft_wait_ms,
                self.cfg.vad.smart_turn.max_incomplete_wait_ms,
            )
            if pred.inference_ms > 0:
                self.runtime.metrics.record_smart_turn(pred.inference_ms)
            if not pred.is_complete:
                if not self._incomplete_notified:
                    self._incomplete_notified = True
                    await self._emit("turn.incomplete_pause", pred.model_dump())
                return
            await self._commit_utterance(audio_all, pred.model_dump())
        else:
            await self._commit_utterance(
                audio_all,
                {"is_complete": True, "probability": 1.0, "silence_ms": self._silence_ms, "reason": "vad_silence"},
            )

    async def _maybe_emit_partial(self) -> None:
        now = time.monotonic()
        interval_s = self.cfg.stt.streaming_partial_interval_ms / 1000.0
        if self._partial_inflight or (now - self._last_partial_at) < interval_s:
            return
        if not self._utterance_frames:
            return
        self._partial_inflight = True
        self._last_partial_at = now
        audio_snap = normalize_speech_rms(np.concatenate(self._utterance_frames))
        turn_id = self.sm.turn_id

        async def _run_partial() -> None:
            try:
                lang = None if self.language_mode in (LanguageMode.AUTO, LanguageMode.HINGLISH) else self.language_mode.value
                # Only use hinglish-swift for live partials when explicitly in Hinglish mode;
                # in English/auto mode, keep the active profile so partials & Smart Turn stay accurate.
                partial_profile = self.stt_profile
                if self.language_mode == LanguageMode.HINGLISH and "hinglish-swift" in self.runtime.cfg.stt.profiles:
                    swift_info = self.runtime.stt.get("hinglish-swift").info()
                    if swift_info.get("downloaded"):
                        partial_profile = "hinglish-swift"
                engine = self.runtime.stt.get(partial_profile)
                res = await asyncio.to_thread(
                    engine.transcribe,
                    audio_snap,
                    lang,
                    self.initial_prompt,
                    self.cfg.stt.beam_size_partial,
                )
                if res.text and res.text != self._last_partial_text and self.sm.turn_id == turn_id:
                    self._last_partial_text = res.text
                    await self._emit(
                        "stt.partial",
                        {
                            "turn_id": turn_id,
                            "text": res.text,
                            "language": res.language,
                            "inference_ms": res.inference_ms,
                        },
                    )
            except Exception as exc:
                logger.debug("Partial STT skipped: %s", exc)
            finally:
                self._partial_inflight = False

        asyncio.create_task(_run_partial())

    async def commit_audio_now(self) -> None:
        """Force-commit any currently buffered utterance (useful for manual turn end or file tests)."""
        if not self._utterance_frames:
            if self._pre_roll:
                audio_all = np.concatenate(list(self._pre_roll))
                self._pre_roll.clear()
                await self._commit_utterance(
                    audio_all,
                    {"is_complete": True, "probability": 1.0, "silence_ms": self._silence_ms, "reason": "manual_commit"},
                )
            else:
                await self._emit(
                    "stt.final",
                    {
                        "turn_id": self.sm.turn_id,
                        "text": "",
                        "language": "en",
                        "language_probability": 1.0,
                        "duration_s": 0.0,
                        "inference_ms": 0.0,
                        "rtf": 0.0,
                        "profile": self.stt_profile,
                        "segments": [],
                    },
                )
            return
        audio_all = np.concatenate(self._utterance_frames)
        await self._commit_utterance(
            audio_all,
            {"is_complete": True, "probability": 1.0, "silence_ms": self._silence_ms, "reason": "manual_commit"},
        )

    async def _commit_utterance(self, audio_all: np.ndarray, turn_meta: dict[str, Any]) -> None:
        turn_id = self.sm.turn_id
        self.sm.commit_turn(str(turn_meta.get("reason", "turn_complete")))
        self._reset_utterance()
        await self._emit("turn.complete", {"turn_id": turn_id, **turn_meta})

        # Optional whole-utterance denoising avoids 32ms chunk-boundary artifacts before Whisper.
        stt_audio = audio_all
        if (
            self.denoiser_enabled
            and self.denoise_mode == "utterance"
            and self.runtime.denoiser.backend_name != "passthrough"
        ):
            stt_audio, denoise_ms = await asyncio.to_thread(
                self.runtime.denoiser.process, stt_audio, self.cfg.audio.input_sample_rate
            )
            if denoise_ms > 0:
                self.runtime.metrics.record_denoiser(denoise_ms)

        # Boost quiet/distant speech via gentle AGC only after VAD confirmed speech.
        boosted_audio = normalize_speech_rms(stt_audio)
        lang = None if self.language_mode in (LanguageMode.AUTO, LanguageMode.HINGLISH) else self.language_mode.value
        engine = self.runtime.stt.get(self.stt_profile)
        result = await asyncio.to_thread(
            _call_transcribe,
            engine,
            boosted_audio,
            lang,
            self.initial_prompt,
            self.cfg.stt.beam_size_final,
            self.word_timestamps,
            self.hotwords,
            self.refine_transcript,
        )
        self.runtime.metrics.record_stt(result.inference_ms)
        # Drop Whisper silence/noise hallucinations before sending to the client/agent.
        if (
            turn_meta.get("reason") != "manual_commit"
            and result.segments
            and all(
                (s.no_speech_prob or 0.0) >= 0.72 and (s.avg_logprob or 0.0) < -0.9
                for s in result.segments
            )
        ):
            logger.debug("Dropped likely noise/silence hallucination: %r", result.text)
            if self.sm.state == ConversationState.THINKING:
                self.sm.reset_idle("noise_hallucination_dropped")
            return
        await self._emit("stt.final", {"turn_id": turn_id, **result.model_dump()})
        if self.sm.state == ConversationState.THINKING:
            self.sm.reset_idle("awaiting_agent_response")

    def _reset_utterance(self) -> None:
        self._utterance_frames = []
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._last_partial_text = ""
        self._incomplete_notified = False
        self.vad.reset()

    async def interrupt(self, reason: str = "client_cancel") -> None:
        """Immediately halt active TTS synthesis & playback and clear pending speech queue."""
        was_speaking = self.sm.state == ConversationState.SPEAKING or not self._tts_queue.empty()
        self.sm.interrupt(reason)
        self._tts_not_paused.set()
        self._sentence_buffer.flush()
        while not self._tts_queue.empty():
            try:
                self._tts_queue.get_nowait()
                self._tts_queue.task_done()
            except asyncio.QueueEmpty:
                break
        if was_speaking:
            self.runtime.metrics.record_interruption()
            await self._emit(
                "tts.interrupted",
                {"reason": reason, "generation_id": self.sm.tts_generation_id},
            )

    @property
    def is_tts_paused(self) -> bool:
        return not self._tts_not_paused.is_set()

    async def pause_tts(self) -> None:
        """Pause active TTS synthesis/streaming without discarding remaining clauses."""
        if not self.is_tts_paused:
            self._tts_not_paused.clear()
            await self._emit("tts.paused", {"generation_id": self.sm.tts_generation_id, "paused": True})

    async def resume_tts(self) -> None:
        """Resume paused TTS synthesis/streaming from the exact next clause/chunk."""
        if self.is_tts_paused:
            self._tts_not_paused.set()
            await self._emit("tts.resumed", {"generation_id": self.sm.tts_generation_id, "paused": False})

    async def toggle_pause_tts(self) -> None:
        if self.is_tts_paused:
            await self.resume_tts()
        else:
            await self.pause_tts()

    async def enqueue_tts_text(
        self,
        text: str,
        is_token_delta: bool = False,
        final: bool = True,
        replace: bool = False,
    ) -> None:
        """Queue full text or incremental LLM token deltas for streaming TTS."""
        if self._closed:
            return
        if replace and (self.sm.state == ConversationState.SPEAKING or not self._tts_queue.empty()):
            await self.interrupt(reason="replaced_by_new_play")
        self._tts_not_paused.set()
        if self.sm.state != ConversationState.SPEAKING:
            self.sm.start_speaking("tts_queued")
            await self._emit("tts.started", {"generation_id": self.sm.tts_generation_id, "voice": self.voice})

        gen_id = self.sm.tts_generation_id
        if is_token_delta:
            clauses = self._sentence_buffer.push(text)
            if final:
                clauses.extend(self._sentence_buffer.flush())
        else:
            # Split large full-text payloads into small speakable clauses for low-latency streaming & fast interrupt
            chunker = StreamingSentenceBuffer(
                min_clause_chars=18,
                max_clause_chars=self.cfg.tts.streaming_chunk_chars,
                first_clause_max_chars=self.cfg.tts.first_clause_max_chars,
            )
            clauses = chunker.push(text)
            clauses.extend(chunker.flush())

        for clause in clauses:
            await self._tts_queue.put((gen_id, clause))
        if final:
            await self._tts_queue.put((gen_id, "__END_OF_UTTERANCE__"))

    async def _tts_loop(self) -> None:
        while not self._closed:
            gen_id, clause = await self._tts_queue.get()
            try:
                await self._tts_not_paused.wait()
                if gen_id != self.sm.tts_generation_id:
                    continue
                if clause == "__END_OF_UTTERANCE__":
                    if self.sm.state == ConversationState.SPEAKING and gen_id == self.sm.tts_generation_id:
                        self._ms_since_tts_finished = 0.0
                        self.sm.finish_speaking("tts_completed")
                        await self._emit("tts.completed", {"generation_id": gen_id})
                    continue

                t_start = time.perf_counter()
                first_chunk_logged = False
                chunks = await asyncio.to_thread(
                    lambda c=clause, v=self.voice, lang=self.language_mode.value, spd=self.speed: list(
                        self.runtime.tts.synthesize_stream(c, voice_id=v, language=lang, speed=spd)
                    )
                )
                for chunk in chunks:
                    await self._tts_not_paused.wait()
                    if self._closed or gen_id != self.sm.tts_generation_id:
                        break
                    if not first_chunk_logged:
                        ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                        self.runtime.metrics.record_tts_ttfa(ttfa_ms)
                        first_chunk_logged = True

                    meta = {
                        "generation_id": gen_id,
                        "sample_rate": chunk.sample_rate,
                        "segment_language": chunk.segment_language,
                        "engine": chunk.engine,
                        "chunk_index": chunk.chunk_index,
                        "synthesis_ms": chunk.synthesis_ms,
                    }
                    if self.audio_output_encoding == "base64_pcm16":
                        await self._emit(
                            "tts.audio_chunk",
                            {
                                **meta,
                                "audio_base64": base64.b64encode(chunk.audio_pcm16).decode("ascii"),
                            },
                        )
                    else:
                        await self._on_audio(chunk.audio_pcm16, meta)
            except Exception as exc:
                logger.exception("TTS loop error")
                await self._emit("error", {"stage": "tts", "message": str(exc)})
            finally:
                self._tts_queue.task_done()

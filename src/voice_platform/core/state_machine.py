"""Deterministic conversation turn and barge-in state machine."""

from __future__ import annotations

from dataclasses import dataclass

from voice_platform.core.types import ConversationState


@dataclass
class StateTransition:
    previous: ConversationState
    current: ConversationState
    reason: str


class TurnStateMachine:
    """Manages full-duplex conversation states and valid transitions."""

    def __init__(self) -> None:
        self.state: ConversationState = ConversationState.IDLE
        self.turn_id: int = 0
        self.tts_generation_id: int = 0

    def transition(self, next_state: ConversationState, reason: str) -> StateTransition:
        prev = self.state
        self.state = next_state
        if next_state == ConversationState.LISTENING and prev in (
            ConversationState.IDLE,
            ConversationState.SPEAKING,
            ConversationState.INTERRUPTED,
            ConversationState.THINKING,
        ):
            self.turn_id += 1
        return StateTransition(previous=prev, current=next_state, reason=reason)

    def start_listening(self, reason: str = "speech_detected") -> StateTransition:
        return self.transition(ConversationState.LISTENING, reason)

    def await_turn_completion(self, reason: str = "pause_detected") -> StateTransition:
        return self.transition(ConversationState.WAIT_TURN_COMPLETE, reason)

    def commit_turn(self, reason: str = "turn_complete") -> StateTransition:
        return self.transition(ConversationState.THINKING, reason)

    def start_speaking(self, reason: str = "tts_started") -> StateTransition:
        self.tts_generation_id += 1
        return self.transition(ConversationState.SPEAKING, reason)

    def interrupt(self, reason: str = "barge_in") -> StateTransition:
        # Increment generation id so any in-flight TTS chunks from the old turn are dropped.
        self.tts_generation_id += 1
        return self.transition(ConversationState.INTERRUPTED, reason)

    def finish_speaking(self, reason: str = "tts_completed") -> StateTransition:
        return self.transition(ConversationState.IDLE, reason)

    def reset_idle(self, reason: str = "reset") -> StateTransition:
        return self.transition(ConversationState.IDLE, reason)

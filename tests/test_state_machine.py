"""Tests for the turn and barge-in conversation state machine."""

from voice_platform.core.state_machine import TurnStateMachine
from voice_platform.core.types import ConversationState


def test_turn_lifecycle_and_barge_in_generation_bump():
    sm = TurnStateMachine()
    assert sm.state == ConversationState.IDLE
    assert sm.turn_id == 0

    sm.start_listening()
    assert sm.state == ConversationState.LISTENING
    assert sm.turn_id == 1

    sm.await_turn_completion()
    assert sm.state == ConversationState.WAIT_TURN_COMPLETE

    # Resuming speech preserves same turn_id
    sm.start_listening("resumed_speech")
    assert sm.turn_id == 1

    sm.commit_turn()
    assert sm.state == ConversationState.THINKING

    sm.start_speaking()
    gen1 = sm.tts_generation_id
    assert sm.state == ConversationState.SPEAKING
    assert gen1 == 1

    # Barge-in bumps tts_generation_id so stale TTS chunks are invalidated
    sm.interrupt("barge_in")
    assert sm.state == ConversationState.INTERRUPTED
    assert sm.tts_generation_id == 2

    sm.start_listening("barge_in_speech")
    assert sm.turn_id == 2

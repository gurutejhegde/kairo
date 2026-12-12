"""Tests for incremental LLM token clause chunker."""

from voice_platform.tts.sentence_stream import StreamingSentenceBuffer


def test_streaming_sentence_buffer_splits_sentences_not_decimals():
    buf = StreamingSentenceBuffer(min_clause_chars=16, max_clause_chars=80)
    emitted: list[str] = []
    tokens = ["The ", "price ", "is ", "3.5 ", "dollars. ", "Kya ", "aap ", "ready ", "hain?"]
    for tok in tokens:
        emitted.extend(buf.push(tok))
    emitted.extend(buf.flush())

    assert emitted == ["The price is 3.5 dollars.", "Kya aap ready hain?"]


def test_streaming_buffer_splits_long_clause_on_comma():
    buf = StreamingSentenceBuffer(min_clause_chars=12, max_clause_chars=40)
    text = "First part of a very long thought, followed by another clause that keeps going"
    emitted = buf.push(text)
    emitted.extend(buf.flush())
    assert len(emitted) >= 2
    assert emitted[0].endswith(",")

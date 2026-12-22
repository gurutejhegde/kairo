"""Unit tests for the uncertainty-aware transcript refinement layer."""

from __future__ import annotations

from kairo.config import SttRefinerConfig
from kairo.core.types import TranscriptionResult, TranscriptSegment, TranscriptWord
from kairo.stt.refiner import assess_uncertainty_and_refine


def test_preserves_raw_text_and_flags_uncertain_words():
    raw = "  ...  We deployed fast   api with   kairo , yesterday. "
    res = TranscriptionResult(
        text=raw,
        language="en",
        segments=[
            TranscriptSegment(
                start_s=0.0,
                end_s=2.5,
                text=raw.strip(),
                avg_logprob=-0.4,
                words=[
                    TranscriptWord(word="We", start_s=0.0, end_s=0.2, probability=0.98),
                    TranscriptWord(word="deployed", start_s=0.2, end_s=0.6, probability=0.92),
                    TranscriptWord(word="kairo", start_s=1.2, end_s=1.6, probability=0.38),
                ],
            )
        ],
    )
    out = assess_uncertainty_and_refine(
        res,
        cfg=SttRefinerConfig(uncertain_word_threshold=0.55, vocabulary=["Kairo"]),
    )
    assert out.raw_text == raw.strip()
    assert out.refined_text == "We deployed fast api with Kairo, yesterday."
    assert out.refinement_applied is True
    assert [w.word for w in out.uncertain_words] == ["kairo"]
    assert "canonicalized:Kairo" in out.refinement_notes
    assert out.avg_word_probability is not None


def test_llm_refiner_guard_rejects_hallucinated_rewrites():
    res = TranscriptionResult(
        text="Turn off the kitchen light.",
        language="en",
        segments=[
            TranscriptSegment(
                start_s=0.0,
                end_s=1.5,
                text="Turn off the kitchen light.",
                avg_logprob=-0.25,
            )
        ],
    )

    def _unsafe_llm(text: str, uncertain: list[TranscriptWord], vocab: list[str]) -> str:
        return "Turn on the bedroom heater and lock the front door immediately."

    out = assess_uncertainty_and_refine(res, llm_refiner=_unsafe_llm)
    assert out.refined_text == "Turn off the kitchen light."
    assert out.raw_text == "Turn off the kitchen light."
    assert "llm_refinement_rejected_by_guard" in out.refinement_notes


def test_needs_clarification_on_low_logprob():
    res = TranscriptionResult(
        text="some mumbled text",
        language="en",
        segments=[
            TranscriptSegment(
                start_s=0.0,
                end_s=1.2,
                text="some mumbled text",
                avg_logprob=-1.15,
            )
        ],
    )
    out = assess_uncertainty_and_refine(res, cfg=SttRefinerConfig(low_logprob_threshold=-0.75))
    assert out.needs_clarification is True

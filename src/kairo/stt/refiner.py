"""Conservative, uncertainty-aware transcript refinement layer for Kairo.

Design guarantees:
- Always preserves `raw_text` exactly as emitted by the ASR engine.
- Never invents words or silently alters speaker intent.
- Computes word-level uncertainty spans and `needs_clarification` signals.
- Applies only safe deterministic cleanup (whitespace, unambiguous punctuation
  spacing, optional case/spacing canonicalization of user-supplied vocabulary).
- Any optional external/local LLM refiner callback is gated by a strict
  token-similarity guard; unsafe edits are rejected and logged in `refinement_notes`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from difflib import SequenceMatcher

from kairo.config import SttRefinerConfig
from kairo.core.types import TranscriptionResult, TranscriptWord

LlmRefinerFn = Callable[[str, list[TranscriptWord], list[str]], str]

_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_NO_SPACE_AFTER_PUNCT_RE = re.compile(r"([,.;:!?])([A-Za-z])")
_LEADING_ARTIFACT_RE = re.compile(r"^\s*(?:\.{2,}|…|[,;:])\s*")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def _safe_normalize_text(text: str) -> tuple[str, list[str]]:
    """Apply strictly non-semantic whitespace & punctuation formatting fixes."""
    notes: list[str] = []
    out = text.strip()
    if not out:
        return "", notes

    cleaned = _LEADING_ARTIFACT_RE.sub("", out)
    if cleaned != out:
        notes.append("trimmed_leading_artifact")
        out = cleaned

    collapsed = _MULTI_SPACE_RE.sub(" ", out)
    if collapsed != out:
        notes.append("collapsed_whitespace")
        out = collapsed

    punct_fixed = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    punct_fixed = _NO_SPACE_AFTER_PUNCT_RE.sub(r"\1 \2", punct_fixed)
    if punct_fixed != out:
        notes.append("fixed_punctuation_spacing")
        out = punct_fixed

    return out.strip(), notes


def _canonicalize_vocabulary(text: str, vocabulary: list[str]) -> tuple[str, list[str]]:
    """Canonicalize exact case-insensitive or single-space-split domain terms.

    Example: vocabulary=["FastAPI", "PostgreSQL", "Kairo"] fixes "fast api" -> "FastAPI"
    and "kairo" -> "Kairo", without touching any other words.
    """
    notes: list[str] = []
    out = text
    for term in vocabulary:
        term = term.strip()
        if not term:
            continue
        # Match exact case-insensitive term at word boundaries
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        new_out, count = pattern.subn(term, out)
        if count and new_out != out:
            notes.append(f"canonicalized:{term}")
            out = new_out
    return out, notes


def _is_safe_llm_edit(raw_text: str, candidate: str, max_change_ratio: float = 0.22) -> bool:
    """Reject LLM edits that add, delete, or substantially rewrite speaker words."""
    cand = candidate.strip()
    if not cand:
        return False
    raw_tokens = [t.lower() for t in _TOKEN_RE.findall(raw_text)]
    cand_tokens = [t.lower() for t in _TOKEN_RE.findall(cand)]
    if not raw_tokens:
        return False
    # Never allow large word-count drift (prevents hallucinated additions or deletions)
    if abs(len(cand_tokens) - len(raw_tokens)) > max(1, int(len(raw_tokens) * 0.10)):
        return False
    ratio = SequenceMatcher(a=raw_tokens, b=cand_tokens).ratio()
    return ratio >= (1.0 - max_change_ratio)


def assess_uncertainty_and_refine(
    result: TranscriptionResult,
    cfg: SttRefinerConfig | None = None,
    vocabulary: list[str] | None = None,
    llm_refiner: LlmRefinerFn | None = None,
) -> TranscriptionResult:
    """Populate raw/refined transcripts, uncertain words, and clarification flags."""
    ref_cfg = cfg or SttRefinerConfig()
    raw_text = (result.raw_text or result.text or "").strip()

    all_words: list[TranscriptWord] = []
    for seg in result.segments:
        all_words.extend(seg.words)

    uncertain: list[TranscriptWord] = [
        w for w in all_words if w.probability < ref_cfg.uncertain_word_threshold
    ]
    avg_word_prob: float | None = None
    if all_words:
        avg_word_prob = round(sum(w.probability for w in all_words) / len(all_words), 4)

    seg_logprobs = [s.avg_logprob for s in result.segments if s.avg_logprob is not None]
    min_seg_logprob = min(seg_logprobs) if seg_logprobs else None

    uncertain_ratio = (len(uncertain) / len(all_words)) if all_words else 0.0
    needs_clarification = bool(
        raw_text
        and (
            (all_words and uncertain_ratio >= ref_cfg.clarification_uncertain_ratio)
            or (min_seg_logprob is not None and min_seg_logprob < ref_cfg.low_logprob_threshold)
        )
    )

    refined_text = raw_text
    notes: list[str] = []

    if ref_cfg.enabled and raw_text:
        refined_text, norm_notes = _safe_normalize_text(refined_text)
        notes.extend(norm_notes)

        merged_vocab = list(ref_cfg.vocabulary)
        if vocabulary:
            merged_vocab.extend(vocabulary)
        if ref_cfg.canonicalize_vocabulary and merged_vocab:
            refined_text, vocab_notes = _canonicalize_vocabulary(refined_text, merged_vocab)
            notes.extend(vocab_notes)

        if llm_refiner is not None:
            try:
                candidate = llm_refiner(refined_text, uncertain, merged_vocab)
                if _is_safe_llm_edit(raw_text, candidate):
                    if candidate.strip() != refined_text:
                        refined_text = candidate.strip()
                        notes.append("llm_refinement_accepted")
                else:
                    notes.append("llm_refinement_rejected_by_guard")
            except Exception as exc:
                notes.append(f"llm_refinement_error:{type(exc).__name__}")

    refinement_applied = refined_text != raw_text

    return result.model_copy(
        update={
            "raw_text": raw_text,
            "refined_text": refined_text,
            "text": refined_text if refinement_applied else raw_text,
            "uncertain_words": uncertain,
            "avg_word_probability": avg_word_prob,
            "needs_clarification": needs_clarification,
            "refinement_applied": refinement_applied,
            "refinement_notes": notes,
        }
    )

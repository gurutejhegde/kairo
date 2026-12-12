"""Tests for Hinglish/English/Devanagari normalization and segmentation."""

from voice_platform.tts.text_normalizer import (
    clean_text_for_speech,
    estimate_hinglish_ratio,
    segment_bilingual_text,
)


def test_markdown_and_abbreviation_cleaning():
    raw = "## Update\nCheck **this** [link](https://example.com/a/b) e.g. `foo()` at ₹500 — 25% off।"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "https://" not in cleaned
    assert "for example" in cleaned
    assert "500 rupees" in cleaned
    assert "25 percent" in cleaned
    assert "।" not in cleaned


def test_bilingual_devanagari_english_segmentation():
    text = "नमस्ते! आज की meeting 4 PM पर shift हो गई है।"
    segs = segment_bilingual_text(text, preferred_language="auto")
    langs = [s.lang for s in segs]
    assert "hi" in langs
    assert "en" in langs
    assert any("meeting" in s.text for s in segs if s.lang == "en")
    assert any("नमस्ते" in s.text for s in segs if s.lang == "hi")


def test_hinglish_ratio_estimator():
    en_ratio = estimate_hinglish_ratio("Please schedule my team meeting tomorrow morning.")
    hi_ratio = estimate_hinglish_ratio("Yaar aaj ka weather bahut accha hai let's go")
    assert en_ratio < 0.2
    assert hi_ratio > 0.35


def test_romanized_hinglish_segments_to_hindi_and_english():
    segs = segment_bilingual_text(
        "Hey, can you check mera calendar? Subah ten AM ko ek call schedule karni hai.",
        preferred_language="hinglish",
    )
    assert any(s.lang == "hi" and "मेरा" in s.text for s in segs)
    assert any(s.lang == "en" and "calendar" in s.text for s in segs)
    # Pure English stays pure English
    en_segs = segment_bilingual_text(
        "Please check my calendar for tomorrow morning.",
        preferred_language="hinglish",
    )
    assert all(s.lang == "en" for s in en_segs)

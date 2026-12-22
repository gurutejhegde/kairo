"""Text normalization and Hinglish/Devanagari/English language segmentation for natural TTS."""

from __future__ import annotations

import re
from dataclasses import dataclass

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_MARKDOWN_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_MARKDOWN_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_EMPHASIS_RE = re.compile(r"(\*{1,3}|_{1,3}|~~)(.*?)\1")
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MARKDOWN_BULLET_RE = re.compile(r"^\s*[-*+•]\s+", re.MULTILINE)
_URL_RE = re.compile(r"https?://([^\s/]+)[^\s]*")

# Unambiguous Romanized Hindi lexical map -> Devanagari so espeak-ng/Kokoro pronounces Hinglish naturally
# without mispronouncing words using American English vowels. Ambiguous English words (e.g. "main", "par",
# "to", "is", "are", "the", "do") are intentionally excluded from unconditional replacement.
_ROMAN_HINDI_TO_DEVANAGARI: dict[str, str] = {
    "namaste": "नमस्ते",
    "namaskar": "नमस्कार",
    "shukriya": "शुक्रिया",
    "dhanyavaad": "धन्यवाद",
    "dhanyawad": "धन्यवाद",
    "yaar": "यार",
    "bhai": "भाई",
    "dost": "दोस्त",
    "aaj": "आज",
    "kal": "कल",
    "abhi": "अभी",
    "subah": "सुबह",
    "shaam": "शाम",
    "raat": "रात",
    "bahut": "बहुत",
    "bohot": "बहुत",
    "accha": "अच्छा",
    "achha": "अच्छा",
    "achcha": "अच्छा",
    "theek": "ठीक",
    "thik": "ठीक",
    "kya": "क्या",
    "hai": "है",
    "hain": "हैं",
    "hoon": "हूँ",
    "hun": "हूँ",
    "tha": "था",
    "thi": "थी",
    "nahi": "नहीं",
    "nahin": "नहीं",
    "haan": "हाँ",
    "kaise": "कैसे",
    "kaisa": "कैसा",
    "kaisi": "कैसी",
    "kyu": "क्यूँ",
    "kyun": "क्यूँ",
    "kyunki": "क्योंकि",
    "lekin": "लेकिन",
    "magar": "मगर",
    "aur": "और",
    "toh": "तो",
    "bhi": "भी",
    "matlab": "मतलब",
    "samjha": "समझा",
    "samjhe": "समझे",
    "batao": "बताओ",
    "bataiye": "बताइए",
    "batana": "बताना",
    "chalo": "चलो",
    "chalte": "चलते",
    "dekho": "देखो",
    "suno": "सुनो",
    "karna": "करना",
    "karni": "करनी",
    "karo": "करो",
    "karein": "करें",
    "karenge": "करेंगे",
    "karunga": "करूँगा",
    "karungi": "करूँगी",
    "raha": "रहा",
    "rahi": "रही",
    "rahe": "रहे",
    "gaya": "गया",
    "gayi": "गयी",
    "gaye": "गये",
    "hua": "हुआ",
    "hui": "हुई",
    "hue": "हुए",
    "mera": "मेरा",
    "meri": "मेरी",
    "mere": "मेरे",
    "tera": "तेरा",
    "tumhara": "तुम्हारा",
    "hamara": "हमारा",
    "aap": "आप",
    "aapka": "आपका",
    "aapki": "आपकी",
    "mein": "में",
    "baje": "बजे",
    "waqt": "वक्त",
    "samay": "समय",
    "jagah": "जगह",
    "kaafi": "काफी",
    "thoda": "थोड़ा",
    "thodi": "थोड़ी",
    "jyada": "ज़्यादा",
    "zyada": "ज़्यादा",
    "kuch": "कुछ",
    "kuchh": "कुछ",
    "koi": "कोई",
    "yahan": "यहाँ",
    "wahan": "वहाँ",
    "idhar": "इधर",
    "udhar": "उधर",
    "phir": "फिर",
    "pehle": "पहले",
    "baad": "बाद",
    "agar": "अगर",
    "bilkul": "बिल्कुल",
    "zaroor": "ज़रूर",
    "sirf": "सिर्फ",
    "mausam": "मौसम",
    "ghar": "घर",
    "kaam": "काम",
    "baat": "बात",
    "sahi": "सही",
    "galat": "गलत",
    "ek": "एक",
    "teen": "तीन",
    "chaar": "चार",
    "paanch": "पाँच",
    "saat": "सात",
    "aath": "आठ",
    "das": "दस",
    "ka": "का",
    "ki": "की",
    "ke": "के",
    "ko": "को",
    "se": "से",
    "woh": "वो",
    "yeh": "यह",
    "lag": "लग",
    "dete": "देते",
    "sakte": "सकते",
    "hum": "हम",
    "ham": "हम",
}

_ROMAN_HINDI_MARKERS = set(_ROMAN_HINDI_TO_DEVANAGARI) | {"par", "main", "do", "sab", "kam", "jab", "tab"}

_ABBREVIATIONS = (
    (re.compile(r"(?<!\w)e\.g\.(?!\w)", re.IGNORECASE), "for example"),
    (re.compile(r"(?<!\w)i\.e\.(?!\w)", re.IGNORECASE), "that is"),
    (re.compile(r"(?<!\w)etc\.(?!\w)", re.IGNORECASE), "etcetera"),
    (re.compile(r"(?<!\w)vs\.?(?!\w)", re.IGNORECASE), "versus"),
    (re.compile(r"(?<!\w)Dr\.\s+"), "Doctor "),
    (re.compile(r"(?<!\w)Mr\.\s+"), "Mister "),
    (re.compile(r"(?<!\w)Ms\.\s+"), "Miss "),
    (re.compile(r"₹\s*(\d+)"), r"\1 rupees"),
    (re.compile(r"\$\s*(\d+)"), r"\1 dollars"),
    (re.compile(r"(\d+)\s*%"), r"\1 percent"),
)

_WORD_SPLIT_RE = re.compile(r"^([^A-Za-z0-9\u0900-\u097F]*)([A-Za-z0-9\u0900-\u097F']+)([^A-Za-z0-9\u0900-\u097F]*)$")


@dataclass
class SpeechSegment:
    text: str
    lang: str  # "en" or "hi"


def clean_text_for_speech(text: str) -> str:
    """Strip markdown artifacts and normalize punctuation/abbreviations for spoken prosody."""
    out = text.strip()
    if not out:
        return ""

    out = _MARKDOWN_CODE_BLOCK_RE.sub(" code snippet ", out)
    out = _MARKDOWN_LINK_RE.sub(r"\1", out)
    out = _URL_RE.sub(r"\1", out)
    out = _MARKDOWN_INLINE_CODE_RE.sub(r"\1", out)
    out = _MARKDOWN_EMPHASIS_RE.sub(r"\2", out)
    out = _MARKDOWN_HEADING_RE.sub("", out)
    out = _MARKDOWN_BULLET_RE.sub("", out)

    for pattern, repl in _ABBREVIATIONS:
        out = pattern.sub(repl, out)

    out = out.replace("।", ". ")
    out = re.sub(r"\.{3,}", ", ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def estimate_hinglish_ratio(text: str) -> float:
    """Estimate fraction of Devanagari + Romanized Hindi tokens in [0.0, 1.0]."""
    tokens = re.findall(r"[\w\u0900-\u097F']+", text.lower())
    if not tokens:
        return 0.0
    hi_count = sum(1 for t in tokens if has_devanagari(t) or t in _ROMAN_HINDI_MARKERS)
    return hi_count / len(tokens)


def normalize_romanized_hinglish(text: str) -> str:
    """Transliterate unambiguous Romanized Hindi words to Devanagari when Hinglish context is clear."""
    if estimate_hinglish_ratio(text) < 0.15 and not has_devanagari(text):
        return text

    parts = text.split(" ")
    out_parts: list[str] = []
    for raw in parts:
        m = _WORD_SPLIT_RE.match(raw)
        if not m:
            out_parts.append(raw)
            continue
        prefix, word, suffix = m.groups()
        mapped = _ROMAN_HINDI_TO_DEVANAGARI.get(word.lower())
        if mapped:
            out_parts.append(f"{prefix}{mapped}{suffix}")
        else:
            out_parts.append(raw)
    return " ".join(out_parts)


def _split_long_clauses(text: str, max_clause_chars: int = 130) -> list[str]:
    """Split text at sentence/clause punctuation for lower streaming TTS TTFA."""
    raw_clauses = re.split(r"(?<=[.?!;])\s+", text.strip())
    clauses: list[str] = []
    for clause in raw_clauses:
        c = clause.strip()
        if not c:
            continue
        if len(c) <= max_clause_chars:
            clauses.append(c)
            continue
        sub_parts = re.split(r"(?<=,)\s+", c)
        cur = ""
        for part in sub_parts:
            if cur and len(cur) + 1 + len(part) > max_clause_chars:
                clauses.append(cur.strip())
                cur = part
            else:
                cur = f"{cur} {part}".strip() if cur else part
        if cur:
            clauses.append(cur.strip())
    return clauses


def segment_bilingual_text(
    text: str,
    preferred_language: str = "auto",
    max_clause_chars: int = 130,
) -> list[SpeechSegment]:
    """Split text into clause-bounded, script-coherent segments for English and Hindi phonemizers."""
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return []

    if preferred_language != "en":
        cleaned = normalize_romanized_hinglish(cleaned)

    clauses = _split_long_clauses(cleaned, max_clause_chars=max_clause_chars)
    segments: list[SpeechSegment] = []

    for clause in clauses:
        if preferred_language == "en" and not has_devanagari(clause):
            segments.append(SpeechSegment(text=clause, lang="en"))
            continue

        if not has_devanagari(clause):
            lang = "hi" if preferred_language == "hi" else "en"
            segments.append(SpeechSegment(text=clause, lang=lang))
            continue

        tokens = re.findall(r"\S+\s*", clause)
        cur_lang: str | None = None
        cur_parts: list[str] = []

        for tok in tokens:
            if _DEVANAGARI_RE.search(tok):
                tok_lang = "hi"
            elif re.search(r"[A-Za-z0-9]", tok):
                tok_lang = "en"
            else:
                tok_lang = cur_lang or ("hi" if preferred_language == "hi" else "en")

            if cur_lang is None:
                cur_lang = tok_lang
                cur_parts.append(tok)
            elif tok_lang == cur_lang:
                cur_parts.append(tok)
            else:
                seg_text = "".join(cur_parts).strip()
                if seg_text:
                    segments.append(SpeechSegment(text=seg_text, lang=cur_lang))
                cur_lang = tok_lang
                cur_parts = [tok]

        if cur_parts and cur_lang is not None:
            seg_text = "".join(cur_parts).strip()
            if seg_text:
                segments.append(SpeechSegment(text=seg_text, lang=cur_lang))

    return segments

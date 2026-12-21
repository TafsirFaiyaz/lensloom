"""Pass 2B: Fast, high-precision offline heuristic rules over extracted OCR text.

Designed to resolve obvious Quran/Hadith cards, AI prompts, code/terminal
screenshots, invoices/receipts, and study notes without spending VLM GPU time,
while conservatively deferring ambiguous quotes, memes, or ornate calligraphy
to Pass 3 (Ollama ``qwen2.5vl:3b``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from organizer.config import OrganizerConfig

# Strip Arabic harakat / tashkeel diacritics so Arabic keyword matching is robust.
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")


def normalize_ocr_text(text: str) -> str:
    """Normalize whitespace and remove Arabic tashkeel marks for rule matching."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text or "")
    # Normalize Alef variants (أ/إ/آ -> ا) for consistent Arabic matching.
    cleaned = re.sub(r"[أإآ]", "ا", cleaned)
    return cleaned


@dataclass(frozen=True)
class RuleMatch:
    primary_label: str
    tags: list[str]
    confidence: float
    reason: str


# --- High-precision rule patterns ---

_QURAN_HADITH_STRONG: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(surah|sura|ayah|ayat|al-?quran|quran)\b", re.IGNORECASE),
    re.compile(
        r"\b(sahih\s+al-?bukhari|sahih\s+bukhari|sahih\s+muslim|sunan\s+abi\s+dawud|"
        r"jami\s+at-?tirmidhi|tirmidhi|ibn\s+majah|hadith|hadeeth|musnad\s+ahmad)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(prophet\s+muhammad|rasulullah|subhanallah|alhamdulillah|astaghfirullah|insha'?allah|jazakallah)\b", re.IGNORECASE),
    re.compile(r"(صحيح\s+البخاري|صحيح\s+مسلم|قال\s+رسول\s+الله|بسم\s+الله\s+الرحمن\s+الرحيم|صدق\s+الله\s+العظيم|سورة\s+\S+|حديث\s+شريف|رواه\s+(البخاري|مسلم|الترمذي|ابو\s+داود))"),
    re.compile(r"(سبحان\s+الله|الحمد\s+لله|لا\s+اله\s+الا\s+الله|استغفر\s+الله|اللهم\s+صل|ﷺ)"),
)

_QURAN_VERSE_REF_RE = re.compile(r"\b(?:quran|surah)\s+[\w'-]+\s*\(?(\d{1,3}:\d{1,3})\)?", re.IGNORECASE)

_PROMPT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(you\s+are\s+(?:a|an)\s+(?:senior|expert|helpful|ai|assistant|engineer|writer|coach|teacher))", re.IGNORECASE),
    re.compile(r"\b(act\s+as\s+(?:a|an)\s+\w+|system\s+prompt|system\s+instruction|prompt\s+template)\b", re.IGNORECASE),
    re.compile(r"\b(chain[- ]of[- ]thought|few[- ]shot|zero[- ]shot|respond\s+only\s+(?:in|with)\s+json)\b", re.IGNORECASE),
    re.compile(r"\b(chatgpt|claude|gemini|openai|anthropic|llm\s+prompt|user_request|gpt-4|gpt-5)\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:prompt|system|assistant|role)\s*:", re.IGNORECASE),
)

_CODE_UI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"traceback\s+\(most\s+recent\s+call\s+last\)", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:def\s+\w+\s*\(|class\s+\w+[\(:]|import\s+\w+|from\s+[\w.]+\s+import\s+)", re.MULTILINE),
    re.compile(r"\b(const|let|var|function|async|await|return|interface|struct|impl)\s+\w+"),
    re.compile(r"(=>|===|!==|::|\{\s*\n|\}\s*;|</\w+>)"),
    re.compile(r"\b(git\s+(?:commit|push|pull|status|checkout)|pip\s+install|npm\s+run|pytest|uvicorn|docker\s+run)\b", re.IGNORECASE),
    re.compile(r"\b(select\s+.+\s+from\s+\w+|create\s+table|http/\d|localhost:\d{2,5}|127\.0\.0\.1:\d{2,5})\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(?:PS\s+[A-Z]:\\|\$\s+\w+|>>>\s+|ERROR\s*:|Exception\s*:|TypeError:|ValueError:)", re.MULTILINE),
)

_DOCS_RECEIPTS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(invoice|receipt|tax\s+invoice|billing\s+statement|bill\s+to|ship\s+to)\b", re.IGNORECASE),
    re.compile(r"\b(subtotal|grand\s+total|total\s+amount|amount\s+due|balance\s+due|vat|sales\s+tax)\b", re.IGNORECASE),
    re.compile(r"\b(transaction\s+id|order\s*(?:id|no|#)|invoice\s*(?:no|#)|payment\s+method|paid\s+by)\b", re.IGNORECASE),
    re.compile(r"\b(boarding\s+pass|e-?ticket|pnr|passport\s+no|national\s+id|nid\s+no|date\s+of\s+birth|license\s+no)\b", re.IGNORECASE),
    re.compile(r"(?:[$€£৳]|USD|BDT|EUR|GBP)\s*\d[\d,]*(?:\.\d{2})?"),
)

_NOTES_STUDY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(lecture\s+\d+|chapter\s+\d+|module\s+\d+|unit\s+\d+|slide\s+\d+)\b", re.IGNORECASE),
    re.compile(r"\b(theorem|corollary|lemma|definition\s*:|proof\s*:|proposition|axiom)\b", re.IGNORECASE),
    re.compile(r"\b(syllabus|midterm|final\s+exam|homework|assignment|exercise\s+\d+|problem\s+set|cheat\s+sheet)\b", re.IGNORECASE),
    re.compile(r"\b(big-?o|time\s+complexity|o\(n\s*log\s*n\)|o\(n\^?2\)|gradient\s+descent|bayes['’]?\s+theorem|eigenvalue)\b", re.IGNORECASE),
)


def _count_hits(text: str, patterns: tuple[re.Pattern[str], ...]) -> int:
    return sum(1 for pat in patterns if pat.search(text))


def apply_fast_rules(ocr_text: str, config: OrganizerConfig) -> RuleMatch | None:
    """Apply high-confidence deterministic OCR rules; return ``None`` if ambiguous."""
    if not ocr_text or len(ocr_text.strip()) < 4:
        return None

    norm = normalize_ocr_text(ocr_text)
    candidates: list[tuple[str, float, str]] = []

    # 1. Quran & Hadith (high precision markers)
    qh_hits = _count_hits(norm, _QURAN_HADITH_STRONG)
    if qh_hits >= 1 or _QURAN_VERSE_REF_RE.search(norm):
        arabic_chars = len(_ARABIC_LETTER_RE.findall(norm))
        conf = 0.94 if (qh_hits >= 2 or arabic_chars >= 15) else 0.86
        candidates.append(
            (
                "quran_hadith",
                conf,
                f"Matched {qh_hits} Quran/Hadith OCR marker(s) (arabic_chars={arabic_chars}).",
            )
        )

    # 2. AI Prompts & LLM Chats (requires >= 2 signals, or 1 unambiguous prompt directive)
    prompt_hits = _count_hits(norm, _PROMPT_PATTERNS)
    if prompt_hits >= 2:
        conf = min(0.94, 0.80 + 0.05 * prompt_hits)
        candidates.append(
            ("prompts", conf, f"Matched {prompt_hits} AI prompt / LLM chat OCR markers.")
        )

    # 3. Code & Terminal / UI Screenshots (requires >= 2 distinct code/terminal signals)
    code_hits = _count_hits(norm, _CODE_UI_PATTERNS)
    if code_hits >= 2:
        conf = min(0.95, 0.78 + 0.06 * code_hits)
        candidates.append(
            ("code_ui", conf, f"Matched {code_hits} code/terminal OCR markers.")
        )

    # 4. Documents & Receipts (requires >= 2 strong document/financial markers)
    doc_hits = _count_hits(norm, _DOCS_RECEIPTS_PATTERNS)
    if doc_hits >= 2:
        conf = min(0.95, 0.78 + 0.06 * doc_hits)
        candidates.append(
            ("documents_receipts", conf, f"Matched {doc_hits} document/receipt OCR markers.")
        )

    # 5. Notes & Study (requires >= 2 academic/study markers)
    study_hits = _count_hits(norm, _NOTES_STUDY_PATTERNS)
    if study_hits >= 2:
        conf = min(0.90, 0.75 + 0.05 * study_hits)
        candidates.append(
            ("notes_study", conf, f"Matched {study_hits} study/lecture note OCR markers.")
        )

    # Keep only categories that exist in the user's categories.yaml!
    valid_candidates = [c for c in candidates if c[0] in config.categories]
    if not valid_candidates:
        return None

    tags = [c[0] for c in valid_candidates]
    primary = config.resolve_primary(tags)

    # Confidence and reason come from the winning primary category (or max confidence).
    primary_entry = next((c for c in valid_candidates if c[0] == primary), valid_candidates[0])
    reasons = "; ".join(c[2] for c in valid_candidates)
    return RuleMatch(
        primary_label=primary,
        tags=tags,
        confidence=round(primary_entry[1], 3),
        reason=reasons,
    )

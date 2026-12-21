"""Pass 2B: Fast, high-precision offline heuristic rules over extracted OCR text.

Resolves obvious Quran/Hadith cards, AI prompts, code/terminal/GitHub/UI
screenshots, documents/forms/receipts, study/architecture notes, and
chat/web screenshots without spending VLM GPU time, while conservatively
deferring visual scenes (anime, memes, scenery, art, quotes) to Pass 3 VLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from organizer.config import OrganizerConfig

# Strip Arabic harakat / tashkeel diacritics so Arabic keyword matching is robust.
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")

# EasyOCR with ['en', 'ar'] occasionally substitutes Arabic-Indic digits
# (٤->e, ٥->o, ٧->v, ٨->n) inside Latin words (e.g. "us٤r5", "/mod٤l", "Fl٤").
_LATIN_ARABIC_DIGIT_MAP = str.maketrans({"٤": "e", "٥": "o", "٧": "v", "٨": "n", "٠": "."})
_MIXED_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9_/-]*[A-Za-z][A-Za-z0-9_/-]*[٤٥٧٨٠][A-Za-z0-9_/-]*|[A-Za-z0-9_/-]*[٤٥٧٨٠][A-Za-z0-9_/-]*[A-Za-z][A-Za-z0-9_/-]*")


def normalize_ocr_text(text: str) -> str:
    """Normalize whitespace, fix Latin/Arabic OCR digit leakage, strip Arabic tashkeel."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text or "")
    cleaned = _MIXED_LATIN_WORD_RE.sub(
        lambda m: m.group(0).translate(_LATIN_ARABIC_DIGIT_MAP),
        cleaned,
    )
    # Normalize Alef variants (أ/إ/آ -> ا) for consistent Arabic matching.
    cleaned = re.sub(r"[أإآ]", "ا", cleaned)
    return cleaned


@dataclass(frozen=True)
class RuleMatch:
    primary_label: str
    tags: list[str]
    confidence: float
    reason: str
    game_title: str | None = None


# NVIDIA GeForce Experience / ShadowPlay / Xbox Game Bar auto-named gameplay screenshots:
# e.g. "007 First Light Screenshot 2026.06.08 - 15.34.55.03.png"
#      "Elden Ring Screenshot 2025.04.12 - 20.11.02.14.png"
_GAME_SCREENSHOT_FILENAME_RE = re.compile(
    r"^(?P<title>[A-Za-z0-9][A-Za-z0-9 '\-:&.!]{1,80}?)\s+Screenshot\s+\d{4}[.\-]\d{2}[.\-]\d{2}\s*[-_]",
    re.IGNORECASE,
)
_GENERIC_APP_PREFIXES: frozenset[str] = frozenset(
    {"desktop", "windows", "chrome", "edge", "firefox", "brave", "explorer", "vlc", "obs", "discord", "code"}
)


def match_filename_rules(file_name: str, config: OrganizerConfig) -> RuleMatch | None:
    """Detect unambiguous overlay-named game screenshots from filename metadata."""
    if "games" not in config.categories or not file_name:
        return None
    m = _GAME_SCREENSHOT_FILENAME_RE.match(file_name.strip())
    if not m:
        return None
    title = m.group("title").strip(" -_")
    if not title or title.lower() in _GENERIC_APP_PREFIXES:
        return None
    return RuleMatch(
        primary_label="games",
        tags=["games"],
        confidence=0.96,
        reason=f"Matched game overlay screenshot filename pattern for '{title}'.",
        game_title=title,
    )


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
    re.compile(r"(?:^|\n)\s*(?:PS\s+[A-Z]:\\|\$\s+\w+|>>>\s+|ERROR\s*:|Exception\s*:|TypeError:|ValueError:|API\s+Error\s*:)", re.MULTILINE),
    # Real desktop/CLI/GitHub/config/Explorer UI screenshots
    re.compile(r"\b(api\s+key|ollama|context\s+length|/model|qwen\s+code|claude\s+code|codex)\b", re.IGNORECASE),
    re.compile(r"\b(search\s+notifications|sort\s+by:\s*newest|group\s+by:\s*date|select\s+all)\b", re.IGNORECASE),
    re.compile(r"(?:\b(pull\s+request|branch|fix\(|feat\(|chore\()|#[0-9]{3,6})", re.IGNORECASE),
    re.compile(r"\b(date\s+modif\w+|file\s*folder|new\s+text\s+document|engine\.?ini|info\.?txt)\b", re.IGNORECASE),
    re.compile(r"\b(steamid=|account_name=|fpkg|exfat|payload|ps5\s+pro)\b", re.IGNORECASE),
    re.compile(r"\b(javascript|typescript|python|github|recharts|meshery)\b", re.IGNORECASE),
    re.compile(r"\b(file\s*\n\s*edit\s*\n\s*view|edit\s+view)\b", re.IGNORECASE),
)

_DOCS_RECEIPTS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(invoice|receipt|tax\s+invoice|billing\s+statement|bill\s+to|ship\s+to)\b", re.IGNORECASE),
    re.compile(r"\b(subtotal|grand\s+total|total\s+amount|amount\s+due|balance\s+due|vat|sales\s+tax)\b", re.IGNORECASE),
    re.compile(r"\b(transaction\s+id|order\s*(?:id|no|#)|invoice\s*(?:no|#)|payment\s+method|paid\s+by)\b", re.IGNORECASE),
    re.compile(r"\b(boarding\s+pass|e-?ticket|pnr|passport\s+no|national\s+id|nid\s+no|date\s+of\s+birth|license\s+no)\b", re.IGNORECASE),
    re.compile(r"(?:[$€£৳]|USD|BDT|EUR|GBP)\s*\d[\d,]*(?:\.\d{2})?"),
    # Job applications, official notices, academic/profile forms
    re.compile(r"\b(job\s+application\s+form|send\s+your\s+pdf|hardcopy\s+applications|following\s+documents)\b", re.IGNORECASE),
    re.compile(r"\b(position\s+name|email\s+subject|publication\s+setup|data\s+validation\s+stage)\b", re.IGNORECASE),
    re.compile(r"\b(add\s+another\s+affiliation|first\s+name\s*:|middle\s+name\s*:|orcid|certifications)\b", re.IGNORECASE),
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
)

_NOTES_STUDY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(lecture\s+\d+|chapter\s+\d+|module\s+\d+|unit\s+\d+|slide\s+\d+)\b", re.IGNORECASE),
    re.compile(r"\b(theorem|corollary|lemma|definition\s*:|proof\s*:|proposition|axiom)\b", re.IGNORECASE),
    re.compile(r"\b(syllabus|midterm|final\s+exam|homework|assignment|exercise\s+\d+|problem\s+set|cheat\s+sheet)\b", re.IGNORECASE),
    re.compile(r"\b(big-?o|time\s+complexity|o\(n\s*log\s*n\)|o\(n\^?2\)|gradient\s+descent|bayes['’]?\s+theorem|eigenvalue)\b", re.IGNORECASE),
    # Architecture diagrams, federated learning / systems papers, university course tables
    re.compile(r"\b(federated\s+learning|federated\s+server|aggregation\s+layer)\b", re.IGNORECASE),
    re.compile(r"\b(blockchain\s+audit|tpm\s+identity|persistent\s+reputation)\b", re.IGNORECASE),
    re.compile(r"\b(business\s+law|corporations\s+law|auditing|taxation|accounting|fundamentals\s+for\s+managers)\b", re.IGNORECASE),
    re.compile(r"\[\d+\s*cp\]|\b(stage\s+\d|interpersonal\s+and\s+commun)\b", re.IGNORECASE),
    re.compile(r"\b(professor|principal|institute\s+of|university|department\s+of|computer\s+science|ixora\s+coccinea|jungle\s+geranium)\b", re.IGNORECASE),
)

_CHATS_WEB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{1,2}[:;]\d{2}\s*(?:am|pm)\b", re.IGNORECASE),
    re.compile(r"\b(rules-and-|blacklisted\s+user|attempted\s+ticket|mention\s+users|the\s+free\s+pub|discord)\b", re.IGNORECASE),
    re.compile(r"\b(having\s+same\s+screenshot|want\s+proof|don'?t\s+bullshit|exact\s+same\s+time)\b", re.IGNORECASE),
)

_GAMES_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(legend\s+of\s+zelda|ocarina\s+of\s+time|ganondorf|hyrulean|triforce)\b", re.IGNORECASE),
    re.compile(r"\b(elden\s+ring|hollow\s+knight|valorant|brawlhalla|genshin\s+impact|cyberpunk\s+2077|red\s+dead\s+redemption|god\s+of\s+war|sekiro|dark\s+souls|minecraft|counter-?strike|dota\s*2)\b", re.IGNORECASE),
    re.compile(r"\b(press\s+start|new\s+game|continue\s+game|load\s+game|game\s+over|boss\s+fight|achievement\s+unlocked|level\s+up|hp\s*/\s*mp)\b", re.IGNORECASE),
    re.compile(r"\b(nintendo|playstation|xbox|steam\s+deck|rated\s+[emtr]\b|esrb)\b", re.IGNORECASE),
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

    # 2. AI Prompts & LLM Chats
    prompt_hits = _count_hits(norm, _PROMPT_PATTERNS)
    if prompt_hits >= 2:
        conf = min(0.94, 0.80 + 0.05 * prompt_hits)
        candidates.append(
            ("prompts", conf, f"Matched {prompt_hits} AI prompt / LLM chat OCR markers.")
        )

    # 3. Code, Terminal, GitHub & System UI Screenshots
    code_hits = _count_hits(norm, _CODE_UI_PATTERNS)
    if code_hits >= 2:
        conf = min(0.95, 0.78 + 0.05 * code_hits)
        candidates.append(
            ("code_ui", conf, f"Matched {code_hits} code/terminal/UI OCR markers.")
        )

    # 4. Documents, Forms & Receipts
    doc_hits = _count_hits(norm, _DOCS_RECEIPTS_PATTERNS)
    if doc_hits >= 2:
        conf = min(0.95, 0.78 + 0.05 * doc_hits)
        candidates.append(
            ("documents_receipts", conf, f"Matched {doc_hits} document/form/receipt OCR markers.")
        )

    # 5. Notes, Diagrams & Study Materials
    study_hits = _count_hits(norm, _NOTES_STUDY_PATTERNS)
    if study_hits >= 2:
        conf = min(0.92, 0.76 + 0.05 * study_hits)
        candidates.append(
            ("notes_study", conf, f"Matched {study_hits} study/diagram/academic OCR markers.")
        )

    # 6. Chats & Web Clippings (Discord, forum, articles)
    chat_hits = _count_hits(norm, _CHATS_WEB_PATTERNS)
    if chat_hits >= 2:
        conf = min(0.90, 0.75 + 0.05 * chat_hits)
        candidates.append(
            ("chats_web", conf, f"Matched {chat_hits} chat/web screenshot OCR markers.")
        )

    # 7. Video Games & Gaming Screenshots
    game_hits = _count_hits(norm, _GAMES_PATTERNS)
    if game_hits >= 2:
        conf = min(0.92, 0.78 + 0.05 * game_hits)
        candidates.append(
            ("games", conf, f"Matched {game_hits} video game OCR markers.")
        )

    # Keep only categories that exist in the user's categories.yaml!
    valid_candidates = [c for c in candidates if c[0] in config.categories]
    if not valid_candidates:
        return None

    tags = [c[0] for c in valid_candidates]
    primary = config.resolve_primary(tags)

    primary_entry = next((c for c in valid_candidates if c[0] == primary), valid_candidates[0])
    reasons = "; ".join(c[2] for c in valid_candidates)
    return RuleMatch(
        primary_label=primary,
        tags=tags,
        confidence=round(primary_entry[1], 3),
        reason=reasons,
    )

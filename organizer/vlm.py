"""Pass 3: 100% offline local VLM classification & scene tagging via Ollama.

Talks exclusively to loopback Ollama (``http://127.0.0.1:11434``) using
``qwen2.5vl:3b`` with strict JSON output validation and explicit VRAM eviction
(``keep_alive: 0``) when the pass completes.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

from organizer.config import LOCAL_HOSTS, OrganizerConfig, load_config
from organizer.db import Database, dumps_json_list, loads_json_list
from organizer.faces import release_gpu_memory
from organizer.ingest import register_heif_support

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VlmClassification:
    primary_label: str
    tags: list[str]
    scene_tags: list[str]
    confidence: float
    reason: str


@dataclass(frozen=True)
class VlmSceneResult:
    scene_tags: list[str]
    reason: str


@dataclass(frozen=True)
class VlmAnimeResult:
    anime_title: str
    confidence: float
    characters: list[str]
    reason: str


@dataclass(frozen=True)
class VlmGameResult:
    game_title: str
    confidence: float
    reason: str


@dataclass(frozen=True)
class OllamaHealth:
    reachable: bool
    model_available: bool
    available_models: list[str]
    error: str | None = None


class VlmBackend(Protocol):
    """Protocol for pluggable local VLM backends (real Ollama HTTP or test double)."""

    def check_health(self) -> OllamaHealth:
        ...

    def generate_json(self, prompt: str, image_b64: str) -> dict[str, Any]:
        ...

    def unload(self) -> None:
        ...


def encode_resized_image_b64(file_path: Path, *, max_dim: int = 1024, quality: int = 85) -> str:
    """Read image read-only, apply EXIF orientation, resize, and JPEG-base64 encode."""
    register_heif_support()
    with Image.open(file_path) as raw:
        img = ImageOps.exif_transpose(raw) or raw
        rgb = img.convert("RGB")
        width, height = rgb.size
        longest = max(width, height)
        if longest > max_dim and longest > 0:
            scale = max_dim / float(longest)
            rgb = rgb.resize(
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Robustly parse JSON returned by a local VLM (handles ```json fences cleanly)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from local VLM")

    # Direct parse first.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: extract JSON block inside markdown fences or outermost braces.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        parsed = json.loads(fence.group(1))
        if isinstance(parsed, dict):
            return parsed

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract JSON object from VLM response: {text[:200]!r}")


class OllamaVlmBackend:
    """Loopback-only HTTP client for Ollama ``/api/generate`` and ``/api/tags``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5vl:3b",
        *,
        timeout_seconds: int = 90,
        batch_keep_alive: str = "5m",
        http_client: httpx.Client | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.hostname not in LOCAL_HOSTS:
            raise ValueError(
                f"Privacy violation: Ollama base_url must be loopback, got {base_url!r}"
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.batch_keep_alive = batch_keep_alive
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=float(timeout_seconds))

    def check_health(self) -> OllamaHealth:
        try:
            resp = self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
            payload = resp.json()
            models = [str(m.get("name", "")) for m in payload.get("models", []) if m.get("name")]
            base_target = self.model.split(":")[0]
            available = any(
                m == self.model or m.startswith(f"{self.model}") or (":" not in self.model and m.split(":")[0] == base_target)
                for m in models
            )
            return OllamaHealth(
                reachable=True,
                model_available=available,
                available_models=models,
                error=None if available else f"Model '{self.model}' not found in Ollama (run: ollama pull {self.model})",
            )
        except Exception as exc:
            return OllamaHealth(
                reachable=False,
                model_available=False,
                available_models=[],
                error=f"Ollama unreachable at {self.base_url}: {exc}",
            )

    def generate_json(self, prompt: str, image_b64: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "keep_alive": self.batch_keep_alive,
            "options": {
                "temperature": 0.1,
                "num_predict": 260,
                "num_ctx": 4096,
            },
        }
        # Deliberately omit Ollama's `format: "json"` GBNF grammar because
        # Ollama 0.40.x + qwen2.5vl hits llama-server GBNF 500 crashes and
        # KV-cache poisoning; our prompt + parse_json_payload() handle JSON safely.
        # If a transient 500 still occurs (e.g. token repeat limit), evict and
        # reload the runner (`keep_alive: 0`) before retrying so one bad image
        # can NEVER poison the rest of the batch!
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = self._client.post(f"{self.base_url}/api/generate", json=body)
                if resp.status_code >= 500 and attempt == 0:
                    logger.warning(
                        "Ollama returned %d (%s); resetting VLM runner and retrying.",
                        resp.status_code,
                        resp.text[:160],
                    )
                    self._reset_runner()
                    time.sleep(0.8)
                    continue
                resp.raise_for_status()
                data = resp.json()
                return parse_json_payload(str(data.get("response", "")))
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    self._reset_runner()
                    time.sleep(0.6)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _reset_runner(self) -> None:
        """Evict a potentially poisoned Ollama runner from VRAM so the next request starts fresh."""
        try:
            self._client.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=10.0,
            )
        except Exception as exc:
            logger.debug("Ignoring Ollama runner reset error: %s", exc)

    def unload(self) -> None:
        """Explicitly evict the VLM from 8 GB VRAM via ``keep_alive: 0``."""
        try:
            self._client.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=10.0,
            )
        except Exception as exc:
            logger.debug("Ignoring Ollama unload error: %s", exc)
        finally:
            if self._owns_client:
                self._client.close()
            release_gpu_memory()


def build_classification_prompt(
    config: OrganizerConfig,
    *,
    ocr_text: str = "",
    face_count: int | None = None,
    social_tag: str | None = None,
    file_name: str = "",
) -> str:
    """Build strict JSON classification prompt driven directly from ``categories.yaml``."""
    snippet = (ocr_text or "").strip()[:1200]
    scene_vocab = ", ".join(config.scene_tags)

    # When Pass 1 confirmed zero faces, omit 'me' and 'others' from the VLM menu
    # so smaller 3B VLMs never confuse the key 'others' with "miscellaneous".
    excluded: set[str] = set()
    if face_count == 0:
        excluded.update({"me", "others"})
    desc_lines = [
        f"- {name}: {config.categories[name].description}"
        for name in config.priority
        if name not in excluded
    ]
    descriptions = "\n".join(desc_lines)

    return (
        "You are an offline, privacy-first image classification engine.\n"
        "Classify the image into ONE primary category from the allowed list below, "
        "optional secondary category tags, and optional scene tags (for real-world photos).\n\n"
        "Allowed categories:\n"
        f"{descriptions}\n\n"
        f"Allowed scene_tags (use ONLY for real photos, else []): [{scene_vocab}]\n\n"
        "Context signals from earlier offline passes:\n"
        f"- file_name: {json.dumps(file_name, ensure_ascii=False)}\n"
        f"- face_count: {face_count if face_count is not None else 'unknown'}\n"
        f"- social_tag: {social_tag or 'unknown'}\n"
        f"- extracted_ocr_text: {json.dumps(snippet, ensure_ascii=False)}\n\n"
        "Important classification guidelines:\n"
        "- Do NOT rely on face_count alone: anime/manga characters, cartoons, video games, and posters trigger face detectors. "
        "Classify anime/manga frames or characters as 'anime' (NOT 'others' and NOT 'quotes' even if subtitles appear), "
        "and classify video game screenshots, gameplay, game menus, covers, or game reviews as 'games' (NOT 'code_ui' and NOT 'others').\n"
        "- Use 'me', 'others', or 'scenery_objects' ONLY for real-world camera photographs.\n"
        "- Use 'code_ui' for terminals, code editors, GitHub/dev pages, OS dialogs, config/text files, or app UIs.\n"
        "- Use 'notes_study' for academic diagrams, architecture charts, lecture slides, curriculum tables, or study sheets.\n"
        "- Use 'documents_receipts' for job applications, web forms, IDs, bills, receipts, or official notices.\n"
        "- Use 'chats_web' for Discord/WhatsApp/Messenger chats (even if a user has an anime username/avatar), social posts, or web articles/reviews.\n"
        "- Pick the best matching category with realistic confidence; only use 'uncategorized' if truly unreadable.\n\n"
        "Respond ONLY with a single valid JSON object matching this exact schema:\n"
        "{\n"
        '  "primary_label": "<one allowed category key>",\n'
        '  "tags": ["<one or more allowed category keys>"],\n'
        '  "scene_tags": ["<zero or more allowed scene_tags>"],\n'
        '  "confidence": 0.0,\n'
        '  "reason": "<brief 1-sentence justification>"\n'
        "}"
    )


def build_scene_prompt(config: OrganizerConfig) -> str:
    """Lightweight prompt to attach controlled ``scene_tags`` to already-classified real photos."""
    scene_vocab = ", ".join(config.scene_tags)
    return (
        "You are an offline photo scene tagger.\n"
        f"Select 1 to 4 applicable tags strictly from this list: [{scene_vocab}].\n"
        "Respond ONLY with valid JSON:\n"
        '{"scene_tags": ["..."], "reason": "<brief 1-sentence scene summary>"}'
    )


def build_anime_title_prompt(*, ocr_text: str = "", file_name: str = "") -> str:
    """Prompt local VLM to identify the anime/manga series title conservatively."""
    snippet = (ocr_text or "").strip()[:400]
    return (
        "You are an offline anime & manga screenshot identifier.\n"
        "Look closely at the characters, art style, outfits, and subtitles to identify which "
        "anime or manga series this image is from.\n\n"
        "Context clues:\n"
        f"- file_name: {json.dumps(file_name, ensure_ascii=False)}\n"
        f"- subtitle_or_ocr_text: {json.dumps(snippet, ensure_ascii=False)}\n\n"
        "Strict rules:\n"
        "- Return the concise official English or widely known Romaji series title ONLY "
        "(do NOT include episode numbers, seasons, or extra commentary).\n"
        "- If you are NOT genuinely confident which anime series this is from, set "
        '"anime_title" to "Unknown" and confidence below 0.50. NEVER guess a random popular anime.\n\n'
        "Respond ONLY with valid JSON:\n"
        "{\n"
        '  "anime_title": "<Official Series Name or Unknown>",\n'
        '  "characters": ["<recognized character names if sure, else []>"],\n'
        '  "confidence": 0.0,\n'
        '  "reason": "<brief visual clue explaining the identification>"\n'
        "}"
    )


_GENERIC_ANIME_TITLES: frozenset[str] = frozenset(
    {
        "",
        "unknown",
        "none",
        "null",
        "n/a",
        "na",
        "anime",
        "manga",
        "anime screenshot",
        "unidentified",
        "not sure",
        "unsure",
        "other",
    }
)


def sanitize_anime_title(raw_title: str | None) -> str:
    """Normalize an anime title string or return ``'Unknown'`` if empty/generic."""
    text = str(raw_title or "").strip().strip('"').strip("'").strip()
    # Strip trailing episode markers like " - Episode 12" or " Ep. 4"
    text = re.sub(r"[\s\-–:|]+(?:episode|ep\.?)\s*\d+.*$", "", text, flags=re.IGNORECASE).strip()
    if text.lower() in _GENERIC_ANIME_TITLES or len(text) < 2:
        return "Unknown"
    return text[:100]


def validate_anime_response(
    raw: dict[str, Any],
    *,
    min_confidence: float = 0.65,
) -> VlmAnimeResult:
    title = sanitize_anime_title(raw.get("anime_title"))
    try:
        conf = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = round(max(0.0, min(1.0, conf)), 3)

    if title == "Unknown" or conf < min_confidence:
        title = "Unknown"

    chars: list[str] = []
    raw_chars = raw.get("characters")
    if isinstance(raw_chars, list):
        for c in raw_chars:
            val = str(c).strip()
            if val and val.lower() not in {"unknown", "none", "n/a"} and val not in chars:
                chars.append(val[:60])

    reason = str(raw.get("reason") or "").strip()[:300]
    return VlmAnimeResult(
        anime_title=title,
        confidence=conf,
        characters=chars[:6],
        reason=reason,
    )


def build_game_title_prompt(*, ocr_text: str = "", file_name: str = "") -> str:
    """Prompt local VLM to identify the video game title conservatively."""
    snippet = (ocr_text or "").strip()[:500]
    return (
        "You are an offline video game screenshot identifier.\n"
        "Look closely at the HUD, characters, art style, title text, and OCR clues to identify "
        "which video game this image is from.\n\n"
        "Context clues:\n"
        f"- file_name: {json.dumps(file_name, ensure_ascii=False)}\n"
        f"- extracted_ocr_text: {json.dumps(snippet, ensure_ascii=False)}\n\n"
        "Strict rules:\n"
        "- Return the concise official video game title ONLY "
        "(do NOT include release year, platform like PS5/PC, or extra commentary).\n"
        "- If you are NOT genuinely confident which video game it is, set "
        '"game_title" to "Unknown" and confidence below 0.50. NEVER guess a random popular game.\n\n'
        "Respond ONLY with valid JSON:\n"
        "{\n"
        '  "game_title": "<Official Game Title or Unknown>",\n'
        '  "confidence": 0.0,\n'
        '  "reason": "<brief visual or text clue explaining the identification>"\n'
        "}"
    )


_GENERIC_GAME_TITLES: frozenset[str] = frozenset(
    {
        "",
        "unknown",
        "none",
        "null",
        "n/a",
        "na",
        "game",
        "games",
        "video game",
        "gameplay",
        "game screenshot",
        "unidentified",
        "not sure",
        "unsure",
        "other",
    }
)


def sanitize_game_title(raw_title: str | None) -> str:
    """Normalize a video game title string or return ``'Unknown'`` if empty/generic."""
    text = str(raw_title or "").strip().strip('"').strip("'").strip()
    # Strip trailing release year e.g. "(1998)" or platform tags like "[PS5]"
    text = re.sub(r"\s*[\(\[]\s*(?:19|20)\d{2}\s*[\)\]]\s*$", "", text).strip()
    text = re.sub(r"\s*[\(\[]\s*(?:pc|ps[1-5]|xbox|switch|steam)\s*[\)\]]\s*$", "", text, flags=re.IGNORECASE).strip()
    if text.lower() in _GENERIC_GAME_TITLES or len(text) < 2:
        return "Unknown"
    return text[:100]


def validate_game_response(
    raw: dict[str, Any],
    *,
    min_confidence: float = 0.65,
) -> VlmGameResult:
    title = sanitize_game_title(raw.get("game_title"))
    try:
        conf = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = round(max(0.0, min(1.0, conf)), 3)

    if title == "Unknown" or conf < min_confidence:
        title = "Unknown"

    reason = str(raw.get("reason") or "").strip()[:300]
    return VlmGameResult(game_title=title, confidence=conf, reason=reason)


def validate_classification_response(
    raw: dict[str, Any],
    config: OrganizerConfig,
    *,
    face_count: int | None = None,
) -> VlmClassification:
    """Sanitize and validate raw VLM JSON against ``categories.yaml``."""
    valid_cats = set(config.categories.keys())
    if face_count == 0:
        # Guard against 3B VLMs treating 'others' as "miscellaneous" on faceless screenshots.
        valid_cats.discard("me")
        valid_cats.discard("others")
    valid_scenes = set(config.scene_tags)
    fallback = config.defaults.fallback_category

    raw_primary = str(raw.get("primary_label") or "").strip().lower()
    raw_tags = raw.get("tags")
    tags: list[str] = []
    if isinstance(raw_tags, list):
        for item in raw_tags:
            key = str(item).strip().lower()
            if key in valid_cats and key not in tags:
                tags.append(key)

    if raw_primary in valid_cats and raw_primary not in tags:
        tags.insert(0, raw_primary)

    # Respect an explicit valid primary_label chosen by the VLM; only fall back
    # to priority resolution when raw_primary is missing/invalid.
    if raw_primary in valid_cats:
        primary = raw_primary
    elif tags:
        primary = config.resolve_primary(tags)
    else:
        primary = fallback
        tags = [fallback]

    raw_scenes = raw.get("scene_tags")
    scene_tags: list[str] = []
    if isinstance(raw_scenes, list) and config.is_real_photo(primary):
        for item in raw_scenes:
            key = str(item).strip().lower()
            if key in valid_scenes and key not in scene_tags:
                scene_tags.append(key)

    try:
        conf = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = round(max(0.0, min(1.0, conf)), 3)
    if primary == fallback and raw_primary not in valid_cats:
        conf = min(conf, 0.35)

    reason = str(raw.get("reason") or "").strip()[:400]
    return VlmClassification(
        primary_label=primary,
        tags=tags,
        scene_tags=scene_tags,
        confidence=conf,
        reason=reason,
    )


def validate_scene_response(raw: dict[str, Any], config: OrganizerConfig) -> VlmSceneResult:
    valid_scenes = set(config.scene_tags)
    raw_scenes = raw.get("scene_tags")
    scene_tags: list[str] = []
    if isinstance(raw_scenes, list):
        for item in raw_scenes:
            key = str(item).strip().lower()
            if key in valid_scenes and key not in scene_tags:
                scene_tags.append(key)
    reason = str(raw.get("reason") or "").strip()[:300]
    return VlmSceneResult(scene_tags=scene_tags, reason=reason)


class VlmEngine:
    """Context-managed Pass 3 VLM client that always unloads Ollama VRAM on exit."""

    def __init__(
        self,
        config: OrganizerConfig | None = None,
        *,
        backend: VlmBackend | None = None,
    ) -> None:
        self.config = config or load_config()
        self.backend: VlmBackend = backend or OllamaVlmBackend(
            base_url=self.config.defaults.ollama_base_url,
            model=self.config.defaults.vlm_model,
            timeout_seconds=self.config.defaults.vlm_timeout_seconds,
        )

    def __enter__(self) -> VlmEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self.backend.unload()

    def check_health(self) -> OllamaHealth:
        return self.backend.check_health()

    def classify_image(
        self,
        file_path: Path,
        *,
        ocr_text: str = "",
        face_count: int | None = None,
        social_tag: str | None = None,
    ) -> VlmClassification:
        b64 = encode_resized_image_b64(
            file_path,
            max_dim=self.config.defaults.vlm_max_image_dim,
        )
        prompt = build_classification_prompt(
            self.config,
            ocr_text=ocr_text,
            face_count=face_count,
            social_tag=social_tag,
            file_name=file_path.name,
        )
        raw = self.backend.generate_json(prompt, b64)
        return validate_classification_response(raw, self.config, face_count=face_count)

    def tag_real_photo_scenes(self, file_path: Path) -> VlmSceneResult:
        b64 = encode_resized_image_b64(
            file_path,
            max_dim=min(768, self.config.defaults.vlm_max_image_dim),
        )
        prompt = build_scene_prompt(self.config)
        raw = self.backend.generate_json(prompt, b64)
        return validate_scene_response(raw, self.config)

    def identify_anime_title(
        self,
        file_path: Path,
        *,
        ocr_text: str = "",
    ) -> VlmAnimeResult:
        b64 = encode_resized_image_b64(
            file_path,
            max_dim=self.config.defaults.vlm_max_image_dim,
        )
        prompt = build_anime_title_prompt(ocr_text=ocr_text, file_name=file_path.name)
        raw = self.backend.generate_json(prompt, b64)
        return validate_anime_response(
            raw,
            min_confidence=self.config.defaults.anime_title_min_confidence,
        )

    def identify_game_title(
        self,
        file_path: Path,
        *,
        ocr_text: str = "",
    ) -> VlmGameResult:
        b64 = encode_resized_image_b64(
            file_path,
            max_dim=self.config.defaults.vlm_max_image_dim,
        )
        prompt = build_game_title_prompt(ocr_text=ocr_text, file_name=file_path.name)
        raw = self.backend.generate_json(prompt, b64)
        return validate_game_response(
            raw,
            min_confidence=self.config.defaults.game_title_min_confidence,
        )


@dataclass
class Pass3Summary:
    classified: int = 0
    scene_tagged: int = 0
    anime_identified: int = 0
    games_identified: int = 0
    auto_resolved: int = 0
    sent_to_review: int = 0
    skipped: int = 0
    errors: int = 0
    ollama_unavailable: bool = False
    message: str = ""


ProgressCallback = Callable[[int, int, str], None]


def run_pass3(
    db: Database,
    config: OrganizerConfig | None = None,
    *,
    force: bool = False,
    tag_real_photo_scenes: bool = True,
    backend: VlmBackend | None = None,
    progress_cb: ProgressCallback | None = None,
) -> Pass3Summary:
    """Run Pass 3 VLM classification on pending images + scene tagging on real photos."""
    cfg = config or load_config()
    summary = Pass3Summary()

    all_rows = [r for r in db.list_images() if r.get("status") != "error"]
    to_classify = [
        r
        for r in all_rows
        if (force and r.get("manual_label") is None)
        or (r.get("status") == "pending" and r.get("manual_label") is None)
    ]

    classify_ids = {int(r["id"]) for r in to_classify}
    to_scene_tag = []
    if tag_real_photo_scenes:
        for r in all_rows:
            if int(r["id"]) in classify_ids:
                continue
            eff = str(r.get("effective_label") or "")
            if cfg.is_real_photo(eff) and (force or not loads_json_list(r.get("scene_tags_json"))):
                to_scene_tag.append(r)

    to_identify_anime = [
        r
        for r in all_rows
        if int(r["id"]) not in classify_ids
        and str(r.get("effective_label") or "") == "anime"
        and str(r.get("anime_title_source") or "none") != "manual"
        and (force or str(r.get("anime_title_source") or "none") == "none")
    ]

    to_identify_games = [
        r
        for r in all_rows
        if int(r["id"]) not in classify_ids
        and str(r.get("effective_label") or "") == "games"
        and str(r.get("game_title_source") or "none") != "manual"
        and (force or str(r.get("game_title_source") or "none") == "none")
    ]

    total_work = len(to_classify) + len(to_scene_tag) + len(to_identify_anime) + len(to_identify_games)
    summary.skipped = max(0, len(all_rows) - len(to_classify))
    if total_work == 0:
        return summary

    with VlmEngine(cfg, backend=backend) as engine:
        health = engine.check_health()
        if not health.reachable or not health.model_available:
            summary.ollama_unavailable = True
            summary.message = health.error or "Ollama model unavailable"
            logger.warning("Skipping Pass 3: %s", summary.message)
            return summary

        step = 0
        newly_classified_anime: list[dict[str, Any]] = []
        newly_classified_games: list[dict[str, Any]] = []
        # 1. Full classification for pending / unresolved items.
        for row in to_classify:
            step += 1
            file_path = Path(str(row["file_path"]))
            if progress_cb is not None:
                progress_cb(step, total_work, str(file_path))

            if not file_path.is_file():
                db.update_image(
                    int(row["id"]),
                    status="error",
                    error_message=f"FileNotFoundError: {file_path}",
                )
                summary.errors += 1
                continue

            try:
                res = engine.classify_image(
                    file_path,
                    ocr_text=str(row.get("ocr_text") or ""),
                    face_count=row.get("face_count"),
                    social_tag=row.get("social_tag"),
                )
            except (UnidentifiedImageError, OSError, ValueError, httpx.HTTPError) as exc:
                logger.warning("Pass 3 VLM classification failed on %s: %s", file_path, exc)
                summary.errors += 1
                continue

            thresh = cfg.threshold_for(res.primary_label)
            new_status = "auto" if res.confidence >= thresh else "review"
            if new_status == "auto":
                summary.auto_resolved += 1
            else:
                summary.sent_to_review += 1

            db.update_image(
                int(row["id"]),
                pred_label=res.primary_label,
                tags_json=dumps_json_list(res.tags),
                scene_tags_json=dumps_json_list(res.scene_tags),
                confidence=res.confidence,
                reason=res.reason,
                status=new_status,
                model_version=f"ollama:{cfg.defaults.vlm_model}",
            )
            summary.classified += 1
            if res.primary_label == "anime" and str(row.get("anime_title_source") or "none") != "manual":
                newly_classified_anime.append(row)
            elif res.primary_label == "games" and str(row.get("game_title_source") or "none") != "manual":
                newly_classified_games.append(row)

        # 2. Lightweight scene tagging for already-classified real photos (me/others/scenery).
        for row in to_scene_tag:
            step += 1
            file_path = Path(str(row["file_path"]))
            if progress_cb is not None:
                progress_cb(step, total_work, str(file_path))

            if not file_path.is_file():
                continue

            try:
                scene_res = engine.tag_real_photo_scenes(file_path)
            except (UnidentifiedImageError, OSError, ValueError, httpx.HTTPError) as exc:
                logger.warning("Pass 3 scene tagging failed on %s: %s", file_path, exc)
                summary.errors += 1
                continue

            if scene_res.scene_tags:
                db.update_image(
                    int(row["id"]),
                    scene_tags_json=dumps_json_list(scene_res.scene_tags),
                )
                summary.scene_tagged += 1

        # 3. Offline anime series title identification for all anime images.
        anime_queue = to_identify_anime + newly_classified_anime
        games_queue = to_identify_games + newly_classified_games
        total_final = total_work + len(newly_classified_anime) + len(newly_classified_games)
        for row in anime_queue:
            step += 1
            file_path = Path(str(row["file_path"]))
            if progress_cb is not None:
                progress_cb(min(step, total_final), total_final, f"Identifying anime: {file_path.name}")

            if not file_path.is_file():
                continue

            try:
                anime_res = engine.identify_anime_title(
                    file_path,
                    ocr_text=str(row.get("ocr_text") or ""),
                )
            except (UnidentifiedImageError, OSError, ValueError, httpx.HTTPError) as exc:
                logger.warning("Pass 3 anime identification failed on %s: %s", file_path, exc)
                summary.errors += 1
                continue

            db.update_image(
                int(row["id"]),
                anime_title=anime_res.anime_title,
                anime_title_source="vlm",
            )
            if anime_res.anime_title != "Unknown":
                summary.anime_identified += 1

        # 4. Offline video game title identification for all games images.
        for row in games_queue:
            step += 1
            file_path = Path(str(row["file_path"]))
            if progress_cb is not None:
                progress_cb(min(step, total_final), total_final, f"Identifying game: {file_path.name}")

            if not file_path.is_file():
                continue

            try:
                game_res = engine.identify_game_title(
                    file_path,
                    ocr_text=str(row.get("ocr_text") or ""),
                )
            except (UnidentifiedImageError, OSError, ValueError, httpx.HTTPError) as exc:
                logger.warning("Pass 3 game identification failed on %s: %s", file_path, exc)
                summary.errors += 1
                continue

            db.update_image(
                int(row["id"]),
                game_title=game_res.game_title,
                game_title_source="vlm",
            )
            if game_res.game_title != "Unknown":
                summary.games_identified += 1

    return summary

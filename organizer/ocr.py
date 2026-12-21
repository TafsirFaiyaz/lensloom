"""Pass 2A: 100% offline multilingual OCR (English + Arabic) via EasyOCR.

Context-managed so EasyOCR's PyTorch models are explicitly freed and
``torch.cuda.empty_cache()`` is invoked before Pass 3 loads Ollama into 8 GB VRAM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from organizer.config import OrganizerConfig, load_config
from organizer.db import Database, dumps_json_list
from organizer.faces import release_gpu_memory
from organizer.ingest import register_heif_support
from organizer.rules import apply_fast_rules, match_filename_rules

logger = logging.getLogger(__name__)

MAX_OCR_IMAGE_DIM = 1600


@dataclass(frozen=True)
class OcrSegment:
    text: str
    confidence: float


class OcrBackend(Protocol):
    """Protocol for pluggable offline OCR backends."""

    def extract(self, image_rgb: np.ndarray) -> list[OcrSegment]:
        ...

    def close(self) -> None:
        ...


def load_image_for_ocr(file_path: Path, *, max_dim: int = MAX_OCR_IMAGE_DIM) -> np.ndarray:
    """Load an image read-only, apply EXIF transpose, downscale oversized frames, return RGB."""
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
        return np.asarray(rgb, dtype=np.uint8)


class EasyOcrBackend:
    """Lazy-initialized EasyOCR wrapper with explicit CUDA VRAM teardown."""

    def __init__(
        self,
        languages: list[str] | None = None,
        *,
        use_gpu: bool = True,
        model_storage_dir: Path | None = None,
    ) -> None:
        self.languages = list(languages or ["en", "ar"])
        self.use_gpu = use_gpu
        self.model_storage_dir = model_storage_dir
        self._reader = None

    def _ensure_loaded(self) -> None:
        if self._reader is not None:
            return
        import easyocr

        gpu_enabled = self.use_gpu
        if gpu_enabled:
            try:
                import torch

                gpu_enabled = bool(torch.cuda.is_available())
            except ImportError:
                gpu_enabled = False

        kwargs: dict[str, object] = {"gpu": gpu_enabled, "verbose": False}
        if self.model_storage_dir is not None:
            kwargs["model_storage_directory"] = str(self.model_storage_dir)

        self._reader = easyocr.Reader(self.languages, **kwargs)
        logger.info("Loaded EasyOCR (%s) gpu=%s", ",".join(self.languages), gpu_enabled)

    def extract(self, image_rgb: np.ndarray) -> list[OcrSegment]:
        self._ensure_loaded()
        assert self._reader is not None
        raw = self._reader.readtext(image_rgb, detail=1, paragraph=False)
        segments: list[OcrSegment] = []
        for item in raw:
            if len(item) < 3:
                continue
            text = str(item[1]).strip()
            conf = float(item[2])
            if text:
                segments.append(OcrSegment(text=text, confidence=conf))
        return segments

    def close(self) -> None:
        if self._reader is not None:
            # Drop PyTorch detector/recognizer references before freeing CUDA cache.
            for attr in ("detector", "recognizer", "converter"):
                if hasattr(self._reader, attr):
                    setattr(self._reader, attr, None)
            self._reader = None
        release_gpu_memory()


class OcrEngine:
    """Context-managed OCR processor that joins qualifying text segments cleanly."""

    def __init__(
        self,
        config: OrganizerConfig | None = None,
        *,
        backend: OcrBackend | None = None,
        use_gpu: bool = True,
        max_dim: int = MAX_OCR_IMAGE_DIM,
    ) -> None:
        self.config = config or load_config()
        self.max_dim = max_dim
        self.backend: OcrBackend = backend or EasyOcrBackend(
            languages=self.config.defaults.ocr_languages,
            use_gpu=use_gpu,
        )

    def __enter__(self) -> OcrEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self.backend.close()

    def extract_text(self, file_path: Path) -> str:
        image_rgb = load_image_for_ocr(file_path, max_dim=self.max_dim)
        segments = self.backend.extract(image_rgb)
        min_conf = self.config.defaults.ocr_min_confidence
        kept = [seg.text.strip() for seg in segments if seg.confidence >= min_conf and seg.text.strip()]
        return "\n".join(kept)


@dataclass
class Pass2Summary:
    processed: int = 0
    skipped: int = 0
    rule_resolved: int = 0
    needs_vlm: int = 0
    errors: int = 0


ProgressCallback = Callable[[int, int, str], None]


def run_pass2(
    db: Database,
    config: OrganizerConfig | None = None,
    *,
    use_gpu: bool = True,
    force: bool = False,
    backend: OcrBackend | None = None,
    progress_cb: ProgressCallback | None = None,
) -> Pass2Summary:
    """Execute Pass 2 (OCR + fast rules) on unresolved/pending images and unload VRAM."""
    cfg = config or load_config()
    summary = Pass2Summary()

    rows = [r for r in db.list_images() if r.get("status") != "error"]
    targets = []
    for r in rows:
        # Skip portraits already resolved confidently in Pass 1 unless force=True.
        if not force and r.get("status") in {"auto", "exported"}:
            summary.skipped += 1
            continue
        if not force and r.get("ocr_text") and r.get("pred_label") and r.get("status") != "pending":
            summary.skipped += 1
            continue
        targets.append(r)

    if not targets:
        return summary

    with OcrEngine(cfg, backend=backend, use_gpu=use_gpu) as engine:
        total = len(targets)
        for idx, row in enumerate(targets, start=1):
            file_path = Path(str(row["file_path"]))
            if progress_cb is not None:
                progress_cb(idx, total, str(file_path))

            if not file_path.is_file():
                db.update_image(
                    int(row["id"]),
                    status="error",
                    error_message=f"FileNotFoundError: {file_path}",
                )
                summary.errors += 1
                continue

            # Fast filename check (e.g. NVIDIA GeForce "<Game> Screenshot YYYY.MM.DD - ...")
            # skips OCR GPU time completely when unambiguous!
            fn_match = match_filename_rules(file_path.name, cfg)
            has_manual = row.get("manual_label") is not None
            if fn_match is not None:
                update_fields: dict[str, object] = {
                    "pred_label": fn_match.primary_label,
                    "tags_json": dumps_json_list(fn_match.tags),
                    "confidence": fn_match.confidence,
                    "reason": fn_match.reason,
                    "model_version": "rules+filename:v1",
                }
                if fn_match.game_title and str(row.get("game_title_source") or "none") != "manual":
                    update_fields["game_title"] = fn_match.game_title
                    update_fields["game_title_source"] = "vlm"
                if not has_manual and row.get("status") != "exported":
                    update_fields["status"] = "auto"
                db.update_image(int(row["id"]), **update_fields)
                summary.rule_resolved += 1
                summary.processed += 1
                continue

            try:
                existing_ocr = str(row.get("ocr_text") or "")
                if not force and existing_ocr.strip():
                    ocr_text = existing_ocr
                else:
                    ocr_text = engine.extract_text(file_path)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                logger.warning("Pass 2 OCR failed on %s: %s", file_path, exc)
                db.update_image(
                    int(row["id"]),
                    status="error",
                    error_message=f"{type(exc).__name__}: {exc}",
                )
                summary.errors += 1
                continue

            update_fields = {"ocr_text": ocr_text}
            rule_match = apply_fast_rules(ocr_text, cfg)

            if rule_match is not None:
                thresh = cfg.threshold_for(rule_match.primary_label)
                update_fields["pred_label"] = rule_match.primary_label
                update_fields["tags_json"] = dumps_json_list(rule_match.tags)
                update_fields["confidence"] = rule_match.confidence
                update_fields["reason"] = rule_match.reason
                update_fields["model_version"] = "rules+easyocr:v1"

                if not has_manual and row.get("status") != "exported":
                    if rule_match.confidence >= thresh:
                        update_fields["status"] = "auto"
                        summary.rule_resolved += 1
                    else:
                        update_fields["status"] = "pending"
                        summary.needs_vlm += 1
            else:
                summary.needs_vlm += 1

            db.update_image(int(row["id"]), **update_fields)
            summary.processed += 1

    return summary

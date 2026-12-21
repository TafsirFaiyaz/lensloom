"""End-to-end tests for sequential VRAM-safe pipeline (Pass 0 -> 1 -> 2 -> 3)."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from organizer.config import load_config
from organizer.db import Database, loads_json_list
from organizer.faces import DetectedFace, l2_normalize
from organizer.ocr import OcrSegment
from organizer.pipeline import run_pipeline
from organizer.vlm import OllamaHealth


def _save_color_png(path: Path, rgb: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 96), color=rgb).save(path, format="PNG")
    return path


def _unit(idx: int) -> np.ndarray:
    v = np.zeros(8, dtype=np.float32)
    v[idx] = 1.0
    return l2_normalize(v)


def test_sequential_vram_safe_pipeline_lifecycle_and_resume(tmp_path: Path) -> None:
    """Verify strict sequential pass teardown (no concurrent models) & full routing."""
    events: list[str] = []

    class TrackingFaceBackend:
        def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
            events.append("face_detect")
            r = int(image_bgr[0, 0, 2])
            if r in (1, 10):  # me_ref and selfie_me
                return [DetectedFace((10, 10, 80, 80), 0.98, _unit(0))]
            return []

        def close(self) -> None:
            events.append("face_close")

    class TrackingOcrBackend:
        def extract(self, image_rgb: np.ndarray) -> list[OcrSegment]:
            events.append("ocr_extract")
            r = int(image_rgb[0, 0, 0])
            if r == 20:
                return [OcrSegment("Surah Al-Fatiha 1:1 بسم الله الرحمن الرحيم", 0.95)]
            if r == 30:
                return [OcrSegment("When you forget to save", 0.91)]
            return []

        def close(self) -> None:
            events.append("ocr_close")

    class TrackingVlmBackend:
        def check_health(self) -> OllamaHealth:
            events.append("vlm_health")
            return OllamaHealth(True, True, ["qwen2.5vl:3b"])

        def generate_json(self, prompt: str, image_b64: str) -> dict[str, Any]:
            events.append("vlm_generate")
            if "photo scene tagger" in prompt.lower():
                return {"scene_tags": ["outdoor", "portrait_selfie"], "reason": "Outdoor selfie."}
            if "When you forget to save" in prompt:
                return {
                    "primary_label": "memes",
                    "tags": ["memes"],
                    "scene_tags": [],
                    "confidence": 0.91,
                    "reason": "Funny captioned meme.",
                }
            # Low-confidence ambiguous item -> must land in Review Queue
            return {
                "primary_label": "wallpapers_art",
                "tags": ["wallpapers_art"],
                "scene_tags": [],
                "confidence": 0.52,
                "reason": "Abstract low-confidence graphic.",
            }

        def unload(self) -> None:
            events.append("vlm_unload")

    me_dir = tmp_path / "me_refs"
    photos = tmp_path / "photos"
    _save_color_png(me_dir / "me.png", (1, 0, 0))
    p_selfie = _save_color_png(photos / "selfie.png", (10, 0, 0))
    p_quran = _save_color_png(photos / "verse.png", (20, 0, 0))
    p_meme = _save_color_png(photos / "meme.png", (30, 0, 0))
    p_ambig = _save_color_png(photos / "ambiguous.png", (40, 0, 0))

    db = Database(tmp_path / "organizer.db")
    cfg = load_config()
    stages_seen: list[str] = []

    summary = run_pipeline(
        [photos],
        db,
        cfg,
        me_refs_dir=me_dir,
        people_refs_dir=tmp_path / "people_refs",
        face_cache_path=tmp_path / "face_cache.npz",
        face_backend=TrackingFaceBackend(),
        ocr_backend=TrackingOcrBackend(),
        vlm_backend=TrackingVlmBackend(),
        progress_cb=lambda stage, cur, tot, msg: stages_seen.append(stage),
    )

    # Assert strict sequential VRAM safety: each pass closes BEFORE the next pass begins!
    assert events.index("face_close") < events.index("ocr_extract")
    assert events.index("ocr_close") < events.index("vlm_health")
    assert events[-1] == "vlm_unload"

    assert summary.pass0 is not None and summary.pass0.ingested == 4
    assert summary.pass1 is not None and summary.pass1.me_matches == 1
    assert summary.pass2 is not None and summary.pass2.rule_resolved == 1
    assert summary.pass3 is not None and summary.pass3.classified == 2
    assert summary.pass3.scene_tagged == 1

    # Verify DB state for every image
    r_selfie = db.get_by_path(p_selfie.resolve())
    assert r_selfie is not None
    assert r_selfie["pred_label"] == "me"
    assert r_selfie["social_tag"] == "solo_me"
    assert r_selfie["status"] == "auto"
    assert loads_json_list(r_selfie["scene_tags_json"]) == ["outdoor", "portrait_selfie"]

    r_quran = db.get_by_path(p_quran.resolve())
    assert r_quran is not None
    assert r_quran["pred_label"] == "quran_hadith"
    assert r_quran["status"] == "auto"
    assert len(db.search_fts("Surah")) == 1

    r_meme = db.get_by_path(p_meme.resolve())
    assert r_meme is not None
    assert r_meme["pred_label"] == "memes"
    assert r_meme["status"] == "auto"

    r_ambig = db.get_by_path(p_ambig.resolve())
    assert r_ambig is not None
    assert r_ambig["pred_label"] == "wallpapers_art"
    assert r_ambig["status"] == "review"  # 0.52 < 0.70 threshold!

    # Idempotent re-run must skip already processed items cleanly
    events.clear()
    rescan = run_pipeline(
        [photos],
        db,
        cfg,
        me_refs_dir=me_dir,
        people_refs_dir=tmp_path / "people_refs",
        face_cache_path=tmp_path / "face_cache.npz",
        face_backend=TrackingFaceBackend(),
        ocr_backend=TrackingOcrBackend(),
        vlm_backend=TrackingVlmBackend(),
    )
    assert rescan.pass0 is not None and rescan.pass0.skipped_unchanged == 4
    assert rescan.pass1 is not None and rescan.pass1.processed == 0
    assert rescan.pass3 is not None and rescan.pass3.classified == 0


def test_pass3_gracefully_skips_when_ollama_unreachable(tmp_path: Path) -> None:
    class DownVlmBackend:
        def __init__(self) -> None:
            self.unloaded = False

        def check_health(self) -> OllamaHealth:
            return OllamaHealth(False, False, [], error="Ollama not running")

        def generate_json(self, prompt: str, image_b64: str) -> dict[str, Any]:
            raise AssertionError("Should not generate when Ollama is unreachable")

        def unload(self) -> None:
            self.unloaded = True

    photos = tmp_path / "photos"
    img = _save_color_png(photos / "test.png", (50, 50, 50))
    db = Database(tmp_path / "down.db")
    cfg = load_config()
    vlm = DownVlmBackend()

    summary = run_pipeline([photos], db, cfg, passes=(0, 3), vlm_backend=vlm)
    assert summary.pass3 is not None
    assert summary.pass3.ollama_unavailable is True
    assert vlm.unloaded is True

    # Row stays 'pending' (not 'error') so it resumes cleanly once Ollama starts
    row = db.get_by_path(img.resolve())
    assert row is not None
    assert row["status"] == "pending"

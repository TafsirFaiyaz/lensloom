"""Unit tests for organizer.faces (Pass 1 enrollment, cosine matching, calibration)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from organizer.config import load_config
from organizer.db import Database, loads_json_list
from organizer.faces import (
    DetectedFace,
    FaceEngine,
    calibrate_folder,
    cosine_similarity,
    format_calibration_report,
    l2_normalize,
    run_pass1,
)


def _save_tagged_image(path: Path, rgb: tuple[int, int, int]) -> Path:
    """Create a tiny image whose top-left pixel uniquely keys our fake detector."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=rgb).save(path, format="PNG")
    return path


class FakeFaceBackend:
    """Deterministic in-memory face backend keyed by the image's top-left RGB pixel."""

    def __init__(self, registry: dict[tuple[int, int, int], list[DetectedFace]]) -> None:
        self.registry = registry
        self.closed = False
        self.call_count = 0

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        self.call_count += 1
        b, g, r = (int(image_bgr[0, 0, 0]), int(image_bgr[0, 0, 1]), int(image_bgr[0, 0, 2]))
        return list(self.registry.get((r, g, b), []))

    def close(self) -> None:
        self.closed = True


def _unit_vec(index: int, dim: int = 16, noise: float = 0.0) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    if noise:
        vec[(index + 1) % dim] = noise
    return l2_normalize(vec)


def test_enrollment_averages_largest_face_and_caches(tmp_path: Path) -> None:
    me_dir = tmp_path / "me_refs"
    people_dir = tmp_path / "people_refs"
    cache_file = tmp_path / "face_profiles.npz"

    v_me_1 = _unit_vec(0, noise=0.05)
    v_me_2 = _unit_vec(0, noise=-0.05)
    v_stranger = _unit_vec(5)
    v_alice = _unit_vec(2)

    _save_tagged_image(me_dir / "ref1.png", (10, 0, 0))
    _save_tagged_image(me_dir / "ref2_group.png", (20, 0, 0))
    _save_tagged_image(me_dir / "ref3_no_face.png", (30, 0, 0))
    _save_tagged_image(people_dir / "Alice" / "a1.png", (40, 0, 0))

    backend = FakeFaceBackend(
        {
            (10, 0, 0): [DetectedFace((10, 10, 110, 110), 0.95, v_me_1)],
            # Two faces in me_refs: larger box is 'me', tiny box is bystander -> largest must win!
            (20, 0, 0): [
                DetectedFace((0, 0, 40, 40), 0.92, v_stranger),
                DetectedFace((50, 50, 200, 200), 0.96, v_me_2),
            ],
            (30, 0, 0): [],
            (40, 0, 0): [DetectedFace((10, 10, 90, 90), 0.94, v_alice)],
        }
    )

    cfg = load_config()
    with FaceEngine(cfg, backend=backend) as engine:
        profiles = engine.enroll_all(me_dir, people_dir, cache_path=cache_file)

    assert backend.closed is True
    assert profiles.me is not None
    assert profiles.me.sample_count == 2
    assert profiles.me.skipped_files == ("ref3_no_face.png",)
    assert cosine_similarity(profiles.me.embedding, _unit_vec(0)) > 0.99
    assert "Alice" in profiles.people
    assert cosine_similarity(profiles.people["Alice"].embedding, v_alice) > 0.99

    # Second load with same refs should hit cache without calling backend.detect()!
    fresh_backend = FakeFaceBackend({})
    with FaceEngine(cfg, backend=fresh_backend) as engine2:
        cached = engine2.enroll_all(me_dir, people_dir, cache_path=cache_file)
    assert fresh_backend.call_count == 0
    assert cached.me is not None
    assert cached.me.sample_count == 2
    assert "Alice" in cached.people


def test_run_pass1_classifies_social_tags_people_and_defers_stripped_unknowns(tmp_path: Path) -> None:
    me_dir = tmp_path / "me_refs"
    people_dir = tmp_path / "people_refs"
    photos_dir = tmp_path / "photos"
    db = Database(tmp_path / "test.db")
    cfg = load_config()

    v_me = _unit_vec(0)
    v_alice = _unit_vec(2)
    v_unknown = _unit_vec(7)

    _save_tagged_image(me_dir / "me.png", (1, 0, 0))
    _save_tagged_image(people_dir / "Alice" / "alice.png", (2, 0, 0))

    p_solo = _save_tagged_image(photos_dir / "solo.png", (10, 0, 0))
    p_group = _save_tagged_image(photos_dir / "group.png", (20, 0, 0))
    p_others_exif = _save_tagged_image(photos_dir / "friends_camera.png", (30, 0, 0))
    p_meme_face = _save_tagged_image(photos_dir / "meme_with_face.png", (40, 0, 0))
    p_scenery = _save_tagged_image(photos_dir / "scenery.png", (50, 0, 0))
    p_manual = _save_tagged_image(photos_dir / "manual_override.png", (60, 0, 0))

    for p, ts_src, manual in [
        (p_solo, "exif", None),
        (p_group, "exif", None),
        (p_others_exif, "exif", None),
        (p_meme_face, "mtime", None),
        (p_scenery, "exif", None),
        (p_manual, "exif", "wallpapers_art"),
    ]:
        db.upsert_image(
            {
                "file_path": str(p),
                "timestamp_source": ts_src,
                "manual_label": manual,
                "status": "auto" if manual else "pending",
            }
        )

    backend = FakeFaceBackend(
        {
            (1, 0, 0): [DetectedFace((0, 0, 100, 100), 0.99, v_me)],
            (2, 0, 0): [DetectedFace((0, 0, 100, 100), 0.99, v_alice)],
            (10, 0, 0): [DetectedFace((0, 0, 100, 100), 0.98, _unit_vec(0, noise=0.1))],
            (20, 0, 0): [
                DetectedFace((0, 0, 80, 80), 0.96, _unit_vec(0, noise=0.05)),
                DetectedFace((100, 0, 180, 80), 0.94, _unit_vec(2, noise=0.05)),
            ],
            (30, 0, 0): [DetectedFace((0, 0, 90, 90), 0.95, v_unknown)],
            (40, 0, 0): [DetectedFace((0, 0, 90, 90), 0.95, v_unknown)],
            (50, 0, 0): [
                # Tiny 12x12 false positive must be filtered out (<28px)
                DetectedFace((5, 5, 17, 17), 0.90, v_me),
            ],
            (60, 0, 0): [DetectedFace((0, 0, 100, 100), 0.98, v_me)],
        }
    )

    summary = run_pass1(
        db,
        cfg,
        me_refs_dir=me_dir,
        people_refs_dir=people_dir,
        cache_path=tmp_path / "cache.npz",
        backend=backend,
    )

    assert backend.closed is True
    assert summary.processed == 6
    assert summary.me_matches == 3
    assert summary.others_matches == 2
    assert summary.no_faces == 1

    solo = db.get_by_path(p_solo)
    assert solo is not None
    assert solo["pred_label"] == "me"
    assert solo["has_me"] == 1
    assert solo["social_tag"] == "solo_me"
    assert solo["status"] == "auto"

    group = db.get_by_path(p_group)
    assert group is not None
    assert group["pred_label"] == "me"
    assert group["face_count"] == 2
    assert group["social_tag"] == "group_with_me"
    assert loads_json_list(group["people_tags_json"]) == ["Alice"]

    friends = db.get_by_path(p_others_exif)
    assert friends is not None
    assert friends["pred_label"] == "others"
    assert friends["social_tag"] == "others_only"
    assert friends["status"] == "auto"

    # EXIF-stripped unknown face stays 'pending' with pred_label=None so anime/memes
    # never pollute the Review Queue as false 'others' before Pass 2/3 VLM runs
    meme = db.get_by_path(p_meme_face)
    assert meme is not None
    assert meme["face_count"] == 1
    assert meme["social_tag"] == "others_only"
    assert meme["pred_label"] is None
    assert meme["status"] == "pending"

    scenery = db.get_by_path(p_scenery)
    assert scenery is not None
    assert scenery["face_count"] == 0
    assert scenery["social_tag"] == "no_people"
    assert scenery["pred_label"] is None
    assert scenery["status"] == "pending"

    # Manual override must remain untouched
    manual = db.get_by_path(p_manual)
    assert manual is not None
    assert manual["manual_label"] == "wallpapers_art"

    # Second run without force=True must be idempotent (0 re-processed)
    backend2 = FakeFaceBackend({})
    rescan = run_pass1(db, cfg, me_refs_dir=me_dir, people_refs_dir=people_dir, backend=backend2)
    assert rescan.processed == 0
    assert rescan.skipped == 6


def test_calibrate_folder_and_report_formatting(tmp_path: Path) -> None:
    me_dir = tmp_path / "me_refs"
    sample_dir = tmp_path / "samples"

    _save_tagged_image(me_dir / "me.png", (1, 0, 0))
    _save_tagged_image(sample_dir / "high.png", (10, 0, 0))
    _save_tagged_image(sample_dir / "low.png", (20, 0, 0))

    v_me = _unit_vec(0)
    backend = FakeFaceBackend(
        {
            (1, 0, 0): [DetectedFace((0, 0, 100, 100), 0.99, v_me)],
            (10, 0, 0): [DetectedFace((0, 0, 100, 100), 0.95, _unit_vec(0, noise=0.1))],
            (20, 0, 0): [DetectedFace((0, 0, 100, 100), 0.95, _unit_vec(4))],
        }
    )

    cfg = load_config()
    entries = calibrate_folder(sample_dir, cfg, me_refs_dir=me_dir, backend=backend)
    assert len(entries) == 2
    assert entries[0].file_name == "high.png"
    assert entries[0].predicted_me is True
    assert entries[1].file_name == "low.png"
    assert entries[1].predicted_me is False

    report = format_calibration_report(entries, cfg.defaults.me_similarity_threshold)
    assert "high.png" in report
    assert "Threshold sweep:" in report
    assert pytest.approx(entries[0].me_similarity, abs=0.05) == 0.99

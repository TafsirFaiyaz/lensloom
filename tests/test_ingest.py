"""End-to-end tests for Pass 0 read-only image ingestion (organizer.ingest)."""

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from organizer.config import load_config
from organizer.db import Database
from organizer.exif_geo import TAG_DATETIME_ORIGINAL, TAG_GPS_IFD
from organizer.ingest import compute_sha256, ingest_folders, register_heif_support

TAG_ORIENTATION = 274


def _make_pattern_image(size: tuple[int, int], seed: int = 0) -> Image.Image:
    img = Image.new("RGB", size, color=(200, 210, 220))
    draw = ImageDraw.Draw(img)
    w, h = size
    for i in range(4, min(w, h) // 2 - 4, 10):
        color = ((i * 7 + seed * 37) % 255, (i * 13 + seed * 17) % 255, 80)
        draw.rectangle([i, i, w - i - 1, h - i - 1], outline=color, width=2)
    return img


def test_pass0_ingest_formats_orientation_inheritance_dupes_and_corrupted(tmp_path: Path) -> None:
    src = tmp_path / "photos"
    nested = src / "sub"
    nested.mkdir(parents=True)
    db_path = tmp_path / "data" / "organizer.db"

    # 1. Geotagged JPEG with EXIF Orientation=6 (90° CW -> 120x80 becomes 80x120)
    jpg_path = src / "beach.jpg"
    exif = Image.Exif()
    exif[TAG_DATETIME_ORIGINAL] = "2026:12:12 15:00:00"
    exif[TAG_ORIENTATION] = 6
    exif[TAG_GPS_IFD] = {
        1: "N",
        2: (21.0, 25.0, 38.0),
        3: "E",
        4: (92.0, 0.0, 21.0),
    }
    _make_pattern_image((120, 80), seed=1).save(jpg_path, format="JPEG", exif=exif)

    # 2. EXIF-stripped PNG taken 10 minutes later (mtime) -> should inherit Cox's Bazar
    png_path = nested / "whatsapp_share.png"
    _make_pattern_image((160, 160), seed=2).save(png_path, format="PNG")
    ten_min_later = datetime(2026, 12, 12, 15, 10, 0, tzinfo=timezone.utc).timestamp()
    os.utime(png_path, (ten_min_later, ten_min_later))

    # 3. WebP image
    webp_path = src / "art.webp"
    _make_pattern_image((140, 140), seed=3).save(webp_path, format="WEBP")

    # 4. HEIC image via pillow-heif
    heic_supported = register_heif_support()
    heic_path = nested / "iphone_shot.heic"
    if heic_supported:
        _make_pattern_image((100, 100), seed=4).save(heic_path, format="HEIF")

    # 5. Corrupted JPEG -> must be logged as status='error' without crashing scan
    bad_path = src / "corrupted.jpg"
    bad_path.write_bytes(b"not-a-valid-jpeg-payload")

    # Snapshot source checksums & mtimes to enforce read-only guarantee
    before_stats = {
        p: (p.stat().st_mtime, compute_sha256(p))
        for p in src.rglob("*")
        if p.is_file()
    }

    cfg = load_config()
    db = Database(db_path)

    summary = ingest_folders([src], db, cfg)
    expected_total = 5 if heic_supported else 4
    assert summary.scanned == expected_total
    assert summary.errors == 1
    assert summary.ingested == expected_total - 1
    assert summary.geocoded == 1
    assert summary.locations_inherited >= 1

    # Verify EXIF orientation was respected (120x80 transposed -> 80x120)
    beach_row = db.get_by_path(jpg_path.resolve())
    assert beach_row is not None
    assert beach_row["width"] == 80
    assert beach_row["height"] == 120
    assert beach_row["location_country"] == "Bangladesh"
    assert "Cox" in beach_row["location_city"]
    assert beach_row["location_source"] == "exif"
    assert beach_row["event_id"] is not None

    # Verify EXIF-stripped PNG inherited Cox's Bazar from the nearby geotagged JPEG
    png_row = db.get_by_path(png_path.resolve())
    assert png_row is not None
    assert png_row["timestamp_source"] == "mtime"
    assert png_row["location_source"] == "inherited"
    assert png_row["location_city"] == beach_row["location_city"]

    # Verify HEIC decoded cleanly
    if heic_supported:
        heic_row = db.get_by_path(heic_path.resolve())
        assert heic_row is not None
        assert heic_row["status"] == "pending"
        assert heic_row["width"] == 100

    # Verify corrupted file logged cleanly
    bad_row = db.get_by_path(bad_path.resolve())
    assert bad_row is not None
    assert bad_row["status"] == "error"
    assert bad_row["error_message"]

    # Verify read-only guarantee: every source file has identical mtime & sha256
    for p, (orig_mtime, orig_hash) in before_stats.items():
        assert p.stat().st_mtime == orig_mtime
        assert compute_sha256(p) == orig_hash

    # Mark beach.jpg as classified, add an exact byte-for-byte duplicate, and re-scan
    db.update_image(
        int(beach_row["id"]),
        pred_label="scenery_objects",
        confidence=0.92,
        reason="Coastal landscape",
        status="auto",
    )
    dup_path = nested / "beach_copy.jpg"
    shutil.copy2(jpg_path, dup_path)

    rescan = ingest_folders([src], db, cfg)
    assert rescan.skipped_unchanged == expected_total - 1
    assert rescan.ingested == 1
    assert rescan.inherited_duplicates == 1

    dup_row = db.get_by_path(dup_path.resolve())
    assert dup_row is not None
    assert dup_row["sha256"] == beach_row["sha256"]
    assert dup_row["pred_label"] == "scenery_objects"
    assert dup_row["confidence"] == 0.92
    assert dup_row["status"] == "auto"

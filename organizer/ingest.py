"""Pass 0: Read-only recursive image ingestion, EXIF/GPS, hashing, blur & clustering.

Original source folders are NEVER modified. Corrupted or unsupported files are
logged and recorded with ``status='error'`` without crashing the scan.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps, UnidentifiedImageError

from organizer.config import DEFAULT_CONFIG_PATH, OrganizerConfig, load_config
from organizer.db import INHERITABLE_FIELDS, Database
from organizer.exif_geo import (
    cluster_events,
    extract_exif_metadata,
    inherit_missing_locations,
    reverse_geocode_offline,
)
from organizer.quality import assign_burst_groups, compute_blur_score, compute_phash

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
)

_HEIF_REGISTERED = False


def register_heif_support() -> bool:
    """Register pillow-heif opener once so HEIC/HEIF files decode cleanly."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return True
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        _HEIF_REGISTERED = True
        return True
    except ImportError:
        logger.warning("pillow-heif is not installed; HEIC/HEIF images will be skipped.")
        return False


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 content hash in streaming mode (read-only)."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def discover_image_files(roots: list[Path]) -> list[Path]:
    """Recursively discover supported image files across one or more folders."""
    discovered: list[Path] = []
    for root in roots:
        root_path = Path(root)
        if root_path.is_file():
            if root_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered.append(root_path.resolve())
            continue
        if not root_path.is_dir():
            logger.warning("Scan path does not exist or is not a directory: %s", root_path)
            continue
        for candidate in root_path.rglob("*"):
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                discovered.append(candidate.resolve())

    # Deduplicate and sort deterministically.
    return sorted(set(discovered))


@dataclass
class IngestSummary:
    scanned: int = 0
    ingested: int = 0
    skipped_unchanged: int = 0
    inherited_duplicates: int = 0
    errors: int = 0
    geocoded: int = 0
    locations_inherited: int = 0
    burst_groups: int = 0
    events_clustered: int = 0


ProgressCallback = Callable[[int, int, str], None]


def ingest_folders(
    roots: list[str | Path],
    db: Database,
    config: OrganizerConfig | None = None,
    *,
    progress_cb: ProgressCallback | None = None,
) -> IngestSummary:
    """Run Pass 0 over ``roots``: read-only scan, EXIF, hashes, blur, geo & bursts."""
    cfg = config or load_config()
    register_heif_support()

    root_paths = [Path(r) for r in roots]
    files = discover_image_files(root_paths)
    total = len(files)
    summary = IngestSummary(scanned=total)

    for idx, file_path in enumerate(files, start=1):
        if progress_cb is not None:
            progress_cb(idx, total, str(file_path))

        try:
            stat = file_path.stat()
        except OSError as exc:
            logger.warning("Unable to stat %s: %s", file_path, exc)
            summary.errors += 1
            continue

        file_size = stat.st_size
        mtime = stat.st_mtime
        existing = db.get_by_path(file_path)

        # Idempotent skip if unchanged and previously succeeded.
        if (
            existing is not None
            and existing.get("status") != "error"
            and existing.get("file_size") == file_size
            and abs(float(existing.get("mtime") or 0.0) - mtime) < 1e-3
            and existing.get("sha256")
            and existing.get("phash")
        ):
            summary.skipped_unchanged += 1
            continue

        try:
            sha256 = compute_sha256(file_path)
            with Image.open(file_path) as raw_img:
                exif_meta = extract_exif_metadata(raw_img, file_path)
                img = ImageOps.exif_transpose(raw_img)
                if img is None:
                    img = raw_img
                width, height = img.size
                rgb = img.convert("RGB")
                blur_score = compute_blur_score(rgb)
                phash = compute_phash(rgb)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning("Skipping corrupted/unreadable image %s: %s", file_path, exc)
            db.upsert_image(
                {
                    "file_path": str(file_path),
                    "file_name": file_path.name,
                    "file_size": file_size,
                    "mtime": mtime,
                    "status": "error",
                    "error_message": f"{type(exc).__name__}: {exc}",
                }
            )
            summary.errors += 1
            continue

        record: dict[str, object] = {
            "file_path": str(file_path),
            "file_name": file_path.name,
            "file_size": file_size,
            "mtime": mtime,
            "width": width,
            "height": height,
            "sha256": sha256,
            "phash": phash,
            "taken_at": exif_meta.taken_at,
            "timestamp_source": exif_meta.timestamp_source,
            "year_month": exif_meta.year_month,
            "gps_lat": exif_meta.gps_lat,
            "gps_lon": exif_meta.gps_lon,
            "location_country": "Unknown",
            "location_city": "Unknown",
            "location_source": "none",
            "blur_score": blur_score,
            "is_blurry": 1 if blur_score < cfg.defaults.blur_laplacian_threshold else 0,
            "status": "pending",
            "error_message": None,
        }

        # Preserve manual overrides if the file was modified in place and re-scanned.
        if existing is not None and existing.get("manual_label") is not None:
            record["manual_label"] = existing["manual_label"]

        # Exact duplicate label inheritance (if another identical file is already classified).
        dup = db.find_classified_duplicate(sha256, exclude_path=str(file_path))
        if dup is not None:
            for field in INHERITABLE_FIELDS:
                if field == "manual_label" and record.get("manual_label") is not None:
                    continue
                record[field] = dup[field]
            record["status"] = "auto" if dup.get("status") == "exported" else dup["status"]
            summary.inherited_duplicates += 1

        db.upsert_image(record)
        summary.ingested += 1

    # Post-scan offline enrichment across all non-error records in the database.
    all_images = [r for r in db.list_images() if r.get("status") != "error"]
    if not all_images:
        return summary

    # 1. Batch offline reverse-geocoding for any row with GPS coords not yet geocoded.
    to_geocode = [
        r
        for r in all_images
        if r.get("gps_lat") is not None
        and r.get("gps_lon") is not None
        and r.get("location_source") != "exif"
    ]
    if to_geocode:
        coords = [(float(r["gps_lat"]), float(r["gps_lon"])) for r in to_geocode]
        geo_results = reverse_geocode_offline(coords)
        geo_updates: list[tuple[int, dict[str, object]]] = []
        for rec, (country, city) in zip(to_geocode, geo_results):
            rec["location_country"] = country
            rec["location_city"] = city
            rec["location_source"] = "exif"
            geo_updates.append(
                (
                    int(rec["id"]),
                    {
                        "location_country": country,
                        "location_city": city,
                        "location_source": "exif",
                    },
                )
            )
        db.bulk_update_fields(geo_updates)
        summary.geocoded = len(geo_updates)

    # 2. Inherit location for EXIF-stripped photos within N minutes of a geotagged anchor.
    inherited = inherit_missing_locations(
        all_images,
        max_delta_minutes=cfg.defaults.location_inherit_minutes,
    )
    if inherited:
        inherit_updates: list[tuple[int, dict[str, object]]] = []
        by_id = {int(r["id"]): r for r in all_images}
        for image_id, (country, city, source) in inherited.items():
            rec = by_id[image_id]
            rec["location_country"] = country
            rec["location_city"] = city
            rec["location_source"] = source
            inherit_updates.append(
                (
                    image_id,
                    {
                        "location_country": country,
                        "location_city": city,
                        "location_source": source,
                    },
                )
            )
        db.bulk_update_fields(inherit_updates)
        summary.locations_inherited = len(inherit_updates)

    # 3. Auto-Trip / Event clustering by time & distance proximity.
    event_map = cluster_events(
        all_images,
        gap_hours=cfg.defaults.event_gap_hours,
        distance_km=cfg.defaults.event_distance_km,
    )
    if event_map:
        event_updates = [
            (image_id, {"event_id": event_id})
            for image_id, event_id in event_map.items()
        ]
        db.bulk_update_fields(event_updates)
        summary.events_clustered = len(set(event_map.values()))

    # 4. pHash burst grouping across catalog.
    burst_map = assign_burst_groups(
        all_images,
        max_hamming_distance=cfg.defaults.burst_phash_max_distance,
        window_seconds=cfg.defaults.burst_window_seconds,
    )
    burst_updates = [
        (image_id, {"burst_group_id": group_id})
        for image_id, group_id in burst_map.items()
    ]
    db.bulk_update_fields(burst_updates)
    summary.burst_groups = len({g for g in burst_map.values() if g is not None})

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LensLoom Pass 0: read-only image ingestion, EXIF/geo, hashing & blur."
    )
    parser.add_argument(
        "folders",
        nargs="+",
        help="One or more folders (read-only) to recursively scan for images.",
    )
    parser.add_argument(
        "--db",
        default="data/organizer.db",
        help="Path to SQLite database (default: data/organizer.db).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to categories.yaml.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    db = Database(args.db)
    summary = ingest_folders(args.folders, db, cfg)
    print(
        f"Pass 0 complete: scanned={summary.scanned}, ingested={summary.ingested}, "
        f"skipped={summary.skipped_unchanged}, inherited_dupes={summary.inherited_duplicates}, "
        f"errors={summary.errors}, geocoded={summary.geocoded}, "
        f"inherited_loc={summary.locations_inherited}, "
        f"burst_groups={summary.burst_groups}, events={summary.events_clustered}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

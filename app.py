"""LensLoom FastAPI Local Web Backend (100% offline, loopback-only).

Serves the vanilla HTML/CSS/JS dashboard on ``http://127.0.0.1:8000`` with:
- Multi-facet gallery filtering + instant SQLite FTS5 search
- On-the-fly EXIF-transposed JPEG thumbnails (including HEIC/HEIF)
- Background VRAM-safe sequential scan manager with SSE & polling progress
- Review Queue manual labeling (``manual_label`` always wins)
- Face Calibration score inspector & live threshold re-evaluation
- Dry-run Export preview, execution, history & Undo Last Export
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from organizer.config import DEFAULT_CONFIG_PATH, ExportMode, OrganizerConfig, load_config
from organizer.db import Database, dumps_json_list, loads_json_list, sanitize_fts_query
from organizer.exporter import (
    execute_export,
    infer_source_root,
    list_export_runs,
    plan_export,
    undo_export_run,
)
from organizer.ingest import register_heif_support
from organizer.pipeline import run_pipeline
from organizer.vlm import OllamaVlmBackend

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"


# --- Request / Response Schemas ---


class ScanRequest(BaseModel):
    folders: list[str] = Field(default_factory=list)
    passes: list[int] = Field(default_factory=lambda: [0, 1, 2, 3])
    use_gpu: bool = True
    force: bool = False
    me_refs_dir: str = "data/me_refs"
    people_refs_dir: str = "data/people_refs"


class LabelUpdateRequest(BaseModel):
    manual_label: str | None = None
    anime_title: str | None = None
    game_title: str | None = None
    update_manual_label: bool = True
    update_anime_title: bool = False
    update_game_title: bool = False


class ThresholdUpdateRequest(BaseModel):
    me_similarity_threshold: float = Field(..., ge=0.0, le=1.0)
    persist_to_yaml: bool = True
    reapply_to_db: bool = True


class ExportRequest(BaseModel):
    dest_root: str = "sorted"
    mode: ExportMode | None = None
    in_place: bool = False
    template_override: str | None = None
    categories: list[str] | None = None
    image_ids: list[int] | None = None
    include_review: bool = False
    include_pending: bool = False
    include_exported: bool = False
    fallback_to_copy: bool = True


class UndoRequest(BaseModel):
    run_id: int | None = None


class OpenFolderRequest(BaseModel):
    path: str


def _open_path_in_os(target: Path, *, select_file: bool = False) -> None:
    """Open a folder or highlight a specific file in the OS file manager."""
    resolved = target.resolve()
    if sys.platform == "win32":
        if select_file and resolved.is_file():
            subprocess.Popen(["explorer", f"/select,{resolved}"])
        else:
            os.startfile(str(resolved))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        cmd = ["open", "-R", str(resolved)] if select_file else ["open", str(resolved)]
        subprocess.Popen(cmd)
    else:
        folder = resolved.parent if select_file else resolved
        subprocess.Popen(["xdg-open", str(folder)])


# --- Background Single-Flight Scan Manager (8 GB VRAM-safe) ---


class ScanManager:
    """Ensures at most one ML pipeline runs at a time and tracks live progress."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "current": 0,
            "total": 0,
            "percent": 0.0,
            "message": "Ready",
            "error": None,
            "summary": None,
            "seq": 0,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            self._state["seq"] = int(self._state["seq"]) + 1

    def start(
        self,
        *,
        folders: list[str],
        db: Database,
        config: OrganizerConfig,
        passes: tuple[int, ...],
        me_refs_dir: str,
        people_refs_dir: str,
        use_gpu: bool,
        force: bool,
    ) -> bool:
        with self._lock:
            if self._state["running"]:
                return False
            self._state.update(
                {
                    "running": True,
                    "stage": "starting",
                    "current": 0,
                    "total": 0,
                    "percent": 0.0,
                    "message": "Starting offline pipeline...",
                    "error": None,
                    "summary": None,
                    "seq": int(self._state["seq"]) + 1,
                }
            )

        def _worker() -> None:
            def _progress(stage: str, current: int, total: int, msg: str) -> None:
                pct = round((current / total) * 100.0, 1) if total > 0 else 0.0
                self._update(
                    stage=stage,
                    current=current,
                    total=total,
                    percent=pct,
                    message=msg,
                )

            try:
                summary = run_pipeline(
                    folders,
                    db,
                    config,
                    passes=passes,
                    me_refs_dir=me_refs_dir,
                    people_refs_dir=people_refs_dir,
                    use_gpu=use_gpu,
                    force=force,
                    progress_cb=_progress,
                )
                self._update(
                    running=False,
                    stage="done",
                    percent=100.0,
                    message="Pipeline complete.",
                    summary={
                        "passes_run": summary.passes_run,
                        "pass0": asdict(summary.pass0) if summary.pass0 else None,
                        "pass1": asdict(summary.pass1) if summary.pass1 else None,
                        "pass2": asdict(summary.pass2) if summary.pass2 else None,
                        "pass3": asdict(summary.pass3) if summary.pass3 else None,
                    },
                )
            except Exception as exc:
                logger.exception("Background pipeline failed")
                self._update(
                    running=False,
                    stage="error",
                    message=f"Error: {exc}",
                    error=str(exc),
                )

        thread = threading.Thread(target=_worker, name="lensloom-pipeline", daemon=True)
        thread.start()
        return True


# --- Image Query & Thumbnail Helpers ---


def _serialize_image(row: dict[str, Any], duplicate_hashes: set[str]) -> dict[str, Any]:
    sha = str(row.get("sha256") or "")
    return {
        "id": int(row["id"]),
        "file_path": row["file_path"],
        "file_name": row["file_name"],
        "file_size": row.get("file_size", 0),
        "width": row.get("width"),
        "height": row.get("height"),
        "sha256": sha,
        "phash": row.get("phash"),
        "taken_at": row.get("taken_at"),
        "timestamp_source": row.get("timestamp_source"),
        "year_month": row.get("year_month"),
        "gps_lat": row.get("gps_lat"),
        "gps_lon": row.get("gps_lon"),
        "location_country": row.get("location_country") or "Unknown",
        "location_city": row.get("location_city") or "Unknown",
        "location_source": row.get("location_source") or "none",
        "event_id": row.get("event_id"),
        "blur_score": row.get("blur_score"),
        "is_blurry": bool(row.get("is_blurry")),
        "burst_group_id": row.get("burst_group_id"),
        "is_duplicate": bool(sha and sha in duplicate_hashes),
        "face_count": row.get("face_count"),
        "has_me": bool(row.get("has_me")),
        "me_similarity": row.get("me_similarity"),
        "people_tags": loads_json_list(row.get("people_tags_json")),
        "social_tag": row.get("social_tag"),
        "ocr_text": row.get("ocr_text") or "",
        "pred_label": row.get("pred_label"),
        "manual_label": row.get("manual_label"),
        "effective_label": row.get("effective_label")
        or row.get("manual_label")
        or row.get("pred_label")
        or "uncategorized",
        "tags": loads_json_list(row.get("tags_json")),
        "scene_tags": loads_json_list(row.get("scene_tags_json")),
        "anime_title": row.get("anime_title") or "Unknown",
        "anime_title_source": row.get("anime_title_source") or "none",
        "game_title": row.get("game_title") or "Unknown",
        "game_title_source": row.get("game_title_source") or "none",
        "confidence": row.get("confidence"),
        "reason": row.get("reason") or "",
        "status": row.get("status") or "pending",
        "error_message": row.get("error_message"),
        "model_version": row.get("model_version") or "",
        "thumb_url": f"/api/images/{int(row['id'])}/thumb",
        "file_url": f"/api/images/{int(row['id'])}/file",
    }


def _generate_thumbnail_bytes(file_path: Path, max_dim: int = 420) -> bytes:
    register_heif_support()
    with Image.open(file_path) as raw:
        img = ImageOps.exif_transpose(raw) or raw
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=82, optimize=True)
        return buf.getvalue()


def _query_filtered_images(
    db: Database,
    *,
    category: str | None = None,
    country: str | None = None,
    city: str | None = None,
    year_month: str | None = None,
    event_id: str | None = None,
    social_tag: str | None = None,
    person: str | None = None,
    scene_tag: str | None = None,
    anime_title: str | None = None,
    game_title: str | None = None,
    status: str | None = None,
    only_blurry: bool = False,
    only_bursts: bool = False,
    only_duplicates: bool = False,
    review_queue: bool = False,
    confidence_threshold: float = 0.70,
    q: str | None = None,
    limit: int = 120,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    joins = ""
    where: list[str] = []
    params: list[Any] = []

    if q and q.strip():
        fts_expr = sanitize_fts_query(q)
        if not fts_expr:
            return ([], 0)
        joins = "JOIN images_fts ON images_fts.rowid = images.id"
        where.append("images_fts MATCH ?")
        params.append(fts_expr)

    if review_queue:
        where.append("images.status != 'error'")
        where.append("images.manual_label IS NULL")
        where.append(
            "(images.status = 'review' OR (images.status != 'pending' AND images.confidence IS NOT NULL AND images.confidence < ?))"
        )
        params.append(confidence_threshold)
    elif status:
        where.append("images.status = ?")
        params.append(status)
    else:
        where.append("images.status != 'error'")

    if category:
        where.append("COALESCE(images.manual_label, images.pred_label, 'uncategorized') = ?")
        params.append(category)
    if country:
        where.append("images.location_country = ?")
        params.append(country)
    if city:
        where.append("images.location_city = ?")
        params.append(city)
    if year_month:
        where.append("images.year_month = ?")
        params.append(year_month)
    if event_id:
        where.append("images.event_id = ?")
        params.append(event_id)
    if social_tag:
        where.append("images.social_tag = ?")
        params.append(social_tag)
    if person:
        where.append("images.people_tags_json LIKE ?")
        params.append(f'%"{person}"%')
    if scene_tag:
        where.append("images.scene_tags_json LIKE ?")
        params.append(f'%"{scene_tag}"%')
    if anime_title:
        where.append("images.anime_title = ?")
        params.append(anime_title)
    if game_title:
        where.append("images.game_title = ?")
        params.append(game_title)
    if only_blurry:
        where.append("images.is_blurry = 1")
    if only_bursts:
        where.append("images.burst_group_id IS NOT NULL")
    if only_duplicates:
        where.append(
            "images.sha256 IN (SELECT sha256 FROM images WHERE sha256 IS NOT NULL AND sha256 != '' GROUP BY sha256 HAVING COUNT(*) > 1)"
        )

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    order_sql = (
        "ORDER BY COALESCE(images.confidence, 0.0) ASC, images.id ASC"
        if review_queue
        else "ORDER BY COALESCE(images.taken_at, images.created_at) DESC, images.id DESC"
    )

    with db.connect() as conn:
        total_row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM images {joins} {where_sql}",
            params,
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = conn.execute(
            f"""
            SELECT images.*,
                   COALESCE(images.manual_label, images.pred_label, 'uncategorized') AS effective_label
            FROM images
            {joins}
            {where_sql}
            {order_sql}
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        ).fetchall()

    dup_hashes = db.get_duplicate_hashes()
    return ([_serialize_image(dict(r), dup_hashes) for r in rows], total)


def _compute_filters_summary(db: Database, config: OrganizerConfig) -> dict[str, Any]:
    with db.connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, sha256, status, pred_label, manual_label, confidence,
                       location_country, location_city, year_month, event_id,
                       social_tag, people_tags_json, scene_tags_json, anime_title, game_title,
                       is_blurry, burst_group_id,
                       COALESCE(manual_label, pred_label, 'uncategorized') AS effective_label
                FROM images
                """
            ).fetchall()
        ]

    cat_counts: dict[str, int] = {k: 0 for k in config.priority}
    countries: dict[str, int] = {}
    cities: dict[str, int] = {}
    months: dict[str, int] = {}
    events: dict[str, int] = {}
    socials: dict[str, int] = {}
    people: dict[str, int] = {}
    scenes: dict[str, int] = {}
    anime_titles: dict[str, int] = {}
    game_titles: dict[str, int] = {}

    sha_counts: dict[str, int] = {}
    for r in rows:
        if r["status"] == "error":
            continue
        sha = str(r.get("sha256") or "")
        if sha:
            sha_counts[sha] = sha_counts.get(sha, 0) + 1

    total_valid = 0
    error_count = 0
    blurry_count = 0
    burst_count = 0
    duplicate_count = 0
    review_count = 0
    thresh = config.defaults.confidence_threshold

    for r in rows:
        if r["status"] == "error":
            error_count += 1
            continue
        total_valid += 1

        eff = str(r["effective_label"])
        cat_counts[eff] = cat_counts.get(eff, 0) + 1

        if r["manual_label"] is None and (
            r["status"] == "review"
            or (r["confidence"] is not None and float(r["confidence"]) < thresh)
        ):
            review_count += 1

        if r["is_blurry"]:
            blurry_count += 1
        if r["burst_group_id"]:
            burst_count += 1
        sha = str(r.get("sha256") or "")
        if sha and sha_counts.get(sha, 0) > 1:
            duplicate_count += 1

        country = r.get("location_country") or "Unknown"
        if country != "Unknown":
            countries[country] = countries.get(country, 0) + 1
        city = r.get("location_city") or "Unknown"
        if city != "Unknown":
            cities[city] = cities.get(city, 0) + 1
        ym = r.get("year_month")
        if ym:
            months[ym] = months.get(ym, 0) + 1
        ev = r.get("event_id")
        if ev:
            events[ev] = events.get(ev, 0) + 1
        soc = r.get("social_tag")
        if soc:
            socials[soc] = socials.get(soc, 0) + 1

        for p in loads_json_list(r.get("people_tags_json")):
            people[p] = people.get(p, 0) + 1
        for s in loads_json_list(r.get("scene_tags_json")):
            scenes[s] = scenes.get(s, 0) + 1
        if eff == "anime" or (r.get("anime_title") and r.get("anime_title") != "Unknown"):
            at = str(r.get("anime_title") or "Unknown")
            anime_titles[at] = anime_titles.get(at, 0) + 1
        if eff == "games" or (r.get("game_title") and r.get("game_title") != "Unknown"):
            gt = str(r.get("game_title") or "Unknown")
            game_titles[gt] = game_titles.get(gt, 0) + 1

    categories_meta = [
        {
            "key": key,
            "display_name": config.categories[key].display_name,
            "description": config.categories[key].description,
            "is_real_photo": config.categories[key].is_real_photo,
            "hotkey": config.categories[key].hotkey,
            "export_template": config.template_for(key),
            "count": cat_counts.get(key, 0),
        }
        for key in config.priority
    ]

    return {
        "total_images": total_valid,
        "error_count": error_count,
        "review_count": review_count,
        "blurry_count": blurry_count,
        "burst_count": burst_count,
        "duplicate_count": duplicate_count,
        "categories": categories_meta,
        "countries": sorted(countries.items(), key=lambda x: (-x[1], x[0])),
        "cities": sorted(cities.items(), key=lambda x: (-x[1], x[0])),
        "year_months": sorted(months.items(), key=lambda x: x[0], reverse=True),
        "events": sorted(events.items(), key=lambda x: x[0], reverse=True),
        "social_tags": sorted(socials.items(), key=lambda x: (-x[1], x[0])),
        "people": sorted(people.items(), key=lambda x: (-x[1], x[0])),
        "scene_tags": sorted(scenes.items(), key=lambda x: (-x[1], x[0])),
        "anime_titles": sorted(anime_titles.items(), key=lambda x: (x[0] == "Unknown", -x[1], x[0])),
        "game_titles": sorted(game_titles.items(), key=lambda x: (x[0] == "Unknown", -x[1], x[0])),
        "active_source_root": infer_source_root(db),
        "active_undo_run": next(
            (r for r in list_export_runs(db, include_undone=False)),
            None,
        ),
    }


# --- FastAPI Application Factory ---


def create_app(
    *,
    db_path: str | Path = "data/organizer.db",
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    thumbs_dir: str | Path = "data/thumbs",
    manifests_dir: str | Path = "manifests",
) -> FastAPI:
    app = FastAPI(title="LensLoom", version="1.3.0")
    cfg_path = Path(config_path)
    state: dict[str, Any] = {
        "db": Database(db_path),
        "config_path": cfg_path,
        "config": load_config(cfg_path),
        "thumbs_dir": Path(thumbs_dir),
        "manifests_dir": Path(manifests_dir),
        "scanner": ScanManager(),
    }
    state["thumbs_dir"].mkdir(parents=True, exist_ok=True)
    app.state.lensloom = state

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> Response:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>LensLoom API Running</h1>")
        return FileResponse(index_file)

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        cfg: OrganizerConfig = state["config"]
        return {
            "version": cfg.version,
            "defaults": cfg.defaults.model_dump(),
            "priority": cfg.priority,
            "scene_tags": cfg.scene_tags,
            "social_tags": cfg.social_tags,
            "categories": {k: v.model_dump() for k, v in cfg.categories.items()},
        }

    @app.get("/api/health")
    def get_health(check_ollama: bool = False) -> dict[str, Any]:
        cfg: OrganizerConfig = state["config"]
        db: Database = state["db"]
        ollama_info = None
        if check_ollama:
            backend = OllamaVlmBackend(
                base_url=cfg.defaults.ollama_base_url,
                model=cfg.defaults.vlm_model,
            )
            health = backend.check_health()
            ollama_info = asdict(health)
            backend._client.close()
        return {
            "status": "ok",
            "db_path": str(db.db_path),
            "total_images": db.count_images(),
            "scan": state["scanner"].snapshot(),
            "ollama": ollama_info,
        }

    @app.get("/api/filters")
    def get_filters() -> dict[str, Any]:
        return _compute_filters_summary(state["db"], state["config"])

    @app.get("/api/images")
    def list_images_api(
        category: str | None = None,
        country: str | None = None,
        city: str | None = None,
        year_month: str | None = None,
        event_id: str | None = None,
        social_tag: str | None = None,
        person: str | None = None,
        scene_tag: str | None = None,
        anime_title: str | None = None,
        game_title: str | None = None,
        status: str | None = None,
        only_blurry: bool = False,
        only_bursts: bool = False,
        only_duplicates: bool = False,
        review_queue: bool = False,
        q: str | None = None,
        limit: int = Query(120, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        cfg: OrganizerConfig = state["config"]
        items, total = _query_filtered_images(
            state["db"],
            category=category,
            country=country,
            city=city,
            year_month=year_month,
            event_id=event_id,
            social_tag=social_tag,
            person=person,
            scene_tag=scene_tag,
            anime_title=anime_title,
            game_title=game_title,
            status=status,
            only_blurry=only_blurry,
            only_bursts=only_bursts,
            only_duplicates=only_duplicates,
            review_queue=review_queue,
            confidence_threshold=cfg.defaults.confidence_threshold,
            q=q,
            limit=limit,
            offset=offset,
        )
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/images/{image_id}")
    def get_image_detail(image_id: int) -> dict[str, Any]:
        db: Database = state["db"]
        row = db.get_by_id(image_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Image not found")
        return _serialize_image(row, db.get_duplicate_hashes())

    @app.get("/api/images/{image_id}/thumb")
    def get_image_thumb(image_id: int) -> Response:
        db: Database = state["db"]
        row = db.get_by_id(image_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Image not found")
        src = Path(str(row["file_path"]))
        if not src.is_file():
            raise HTTPException(status_code=404, detail="Source file missing on disk")

        key_seed = str(row.get("sha256") or f"{src}:{row.get('mtime')}")
        cache_key = hashlib.sha1(key_seed.encode("utf-8")).hexdigest()[:20]
        cache_file = Path(state["thumbs_dir"]) / f"{cache_key}.jpg"

        if not cache_file.is_file():
            try:
                thumb_bytes = _generate_thumbnail_bytes(src)
                cache_file.write_bytes(thumb_bytes)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Thumbnail generation failed: {exc}")

        return FileResponse(
            cache_file,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/images/{image_id}/file")
    def get_image_file(image_id: int) -> Response:
        db: Database = state["db"]
        row = db.get_by_id(image_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Image not found")
        src = Path(str(row["file_path"]))
        if not src.is_file():
            raise HTTPException(status_code=404, detail="Source file missing on disk")

        # Transcode HEIC/HEIF on the fly so Chromium/Firefox/Edge display it natively.
        if src.suffix.lower() in {".heic", ".heif"}:
            jpg_bytes = _generate_thumbnail_bytes(src, max_dim=2048)
            return Response(content=jpg_bytes, media_type="image/jpeg")
        return FileResponse(src)

    @app.patch("/api/images/{image_id}/label")
    def update_manual_label(image_id: int, req: LabelUpdateRequest) -> dict[str, Any]:
        db: Database = state["db"]
        cfg: OrganizerConfig = state["config"]
        row = db.get_by_id(image_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Image not found")

        if req.update_manual_label:
            if req.manual_label is not None:
                if req.manual_label not in cfg.categories:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unknown category '{req.manual_label}'",
                    )
                new_status = "exported" if row.get("status") == "exported" else "auto"
                db.update_image(image_id, manual_label=req.manual_label, status=new_status)
            else:
                # Clear override -> revert status based on pred_label & confidence.
                pred = row.get("pred_label")
                conf = float(row.get("confidence") or 0.0)
                if pred:
                    thresh = cfg.threshold_for(str(pred))
                    reverted = "auto" if conf >= thresh else "review"
                else:
                    reverted = "pending"
                db.update_image(image_id, manual_label=None, status=reverted)

        if req.update_anime_title:
            cleaned = (req.anime_title or "").strip()
            if cleaned and cleaned.lower() != "unknown":
                db.update_image(image_id, anime_title=cleaned[:100], anime_title_source="manual")
            else:
                db.update_image(image_id, anime_title="Unknown", anime_title_source="none")

        if req.update_game_title:
            cleaned = (req.game_title or "").strip()
            if cleaned and cleaned.lower() != "unknown":
                db.update_image(image_id, game_title=cleaned[:100], game_title_source="manual")
            else:
                db.update_image(image_id, game_title="Unknown", game_title_source="none")

        updated = db.get_by_id(image_id)
        assert updated is not None
        return _serialize_image(updated, db.get_duplicate_hashes())

    # --- Scan Trigger, Live Polling & SSE ---

    @app.post("/api/images/{image_id}/reveal")
    def reveal_image_in_explorer(image_id: int) -> dict[str, Any]:
        db: Database = state["db"]
        row = db.get_by_id(image_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Image not found")
        src = Path(str(row["file_path"]))
        if not src.exists():
            raise HTTPException(status_code=404, detail="Source file missing on disk")
        _open_path_in_os(src, select_file=True)
        return {"revealed": str(src)}

    @app.post("/api/open-folder")
    def open_local_folder(req: OpenFolderRequest) -> dict[str, Any]:
        target = Path(req.path).expanduser()
        if not target.exists():
            # Auto-create standard local workspace directories like data/me_refs or sorted
            if target.parts and target.parts[0] in {"data", "sorted", "manifests"}:
                target.mkdir(parents=True, exist_ok=True)
            else:
                raise HTTPException(status_code=404, detail=f"Folder does not exist: {target}")
        if not target.is_dir():
            target = target.parent
        _open_path_in_os(target, select_file=False)
        return {"opened": str(target.resolve())}

    @app.post("/api/browse-folder")
    def browse_folder() -> dict[str, Any]:
        """Open native local OS folder picker dialog when running on desktop."""
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(title="Select Photo Folder (Read-Only)")
            root.destroy()
            return {"path": selected or ""}
        except Exception as exc:
            return {"path": "", "error": f"Native picker unavailable: {exc}"}

    @app.post("/api/scan/start")
    def start_scan(req: ScanRequest) -> dict[str, Any]:
        scanner: ScanManager = state["scanner"]
        passes = tuple(sorted(set(p for p in req.passes if p in (0, 1, 2, 3))))
        if 0 in passes and not req.folders:
            raise HTTPException(
                status_code=400,
                detail="Provide at least one folder path to run Pass 0 ingestion.",
            )
        for folder in req.folders:
            if not Path(folder).exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"Folder does not exist: {folder}",
                )

        if req.folders:
            state["db"].set_meta("last_scanned_folder", str(Path(req.folders[0]).resolve()))

        started = scanner.start(
            folders=req.folders,
            db=state["db"],
            config=state["config"],
            passes=passes,
            me_refs_dir=req.me_refs_dir,
            people_refs_dir=req.people_refs_dir,
            use_gpu=req.use_gpu,
            force=req.force,
        )
        if not started:
            raise HTTPException(status_code=409, detail="A scan is already running.")
        return {"started": True, "state": scanner.snapshot()}

    @app.get("/api/scan/status")
    def get_scan_status() -> dict[str, Any]:
        return state["scanner"].snapshot()

    @app.get("/api/scan/events")
    async def stream_scan_events() -> StreamingResponse:
        scanner: ScanManager = state["scanner"]

        async def event_stream():
            last_seq = -1
            while True:
                snap = scanner.snapshot()
                if snap["seq"] != last_seq:
                    last_seq = snap["seq"]
                    yield f"data: {json.dumps(snap)}\n\n"
                if not snap["running"] and snap["stage"] in {"done", "error", "idle"}:
                    # Send final state and close stream cleanly so EventSource doesn't stall.
                    break
                await asyncio.sleep(0.35)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # --- Face Calibration Tab ---

    @app.get("/api/calibration")
    def get_calibration(limit: int = Query(200, ge=1, le=1000)) -> dict[str, Any]:
        db: Database = state["db"]
        cfg: OrganizerConfig = state["config"]
        with db.connect() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT images.*,
                           COALESCE(images.manual_label, images.pred_label, 'uncategorized') AS effective_label
                    FROM images
                    WHERE me_similarity IS NOT NULL AND status != 'error'
                    ORDER BY me_similarity DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            ]
        dup_hashes = db.get_duplicate_hashes()
        return {
            "me_similarity_threshold": cfg.defaults.me_similarity_threshold,
            "items": [_serialize_image(r, dup_hashes) for r in rows],
        }

    @app.post("/api/calibration/threshold")
    def update_face_threshold(req: ThresholdUpdateRequest) -> dict[str, Any]:
        cfg: OrganizerConfig = state["config"]
        db: Database = state["db"]
        new_thresh = round(float(req.me_similarity_threshold), 3)
        cfg.defaults.me_similarity_threshold = new_thresh

        if req.persist_to_yaml and cfg_path.is_file():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("defaults"), dict):
                raw["defaults"]["me_similarity_threshold"] = new_thresh
                cfg_path.write_text(
                    yaml.safe_dump(raw, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )

        updated_rows = 0
        if req.reapply_to_db:
            with db.connect() as conn:
                rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM images WHERE me_similarity IS NOT NULL AND status != 'error'"
                    ).fetchall()
                ]
            batch: list[tuple[int, dict[str, Any]]] = []
            for r in rows:
                sim = float(r["me_similarity"])
                fc = int(r.get("face_count") or 1)
                has_me = sim >= new_thresh
                social = ("solo_me" if fc == 1 else "group_with_me") if has_me else "others_only"
                fields: dict[str, Any] = {
                    "has_me": 1 if has_me else 0,
                    "social_tag": social,
                }
                if r.get("manual_label") is None and r.get("pred_label") in {"me", "others", None}:
                    if has_me:
                        margin = max(0.0, sim - new_thresh)
                        conf = round(min(0.98, 0.72 + margin * 1.4), 3)
                        fields.update(
                            {
                                "pred_label": "me",
                                "tags_json": dumps_json_list(["me"] + (["others"] if fc > 1 else [])),
                                "confidence": conf,
                                "status": "exported" if r["status"] == "exported" else "auto",
                            }
                        )
                    else:
                        fields.update(
                            {
                                "pred_label": "others",
                                "tags_json": dumps_json_list(["others"]),
                                "status": "exported"
                                if r["status"] == "exported"
                                else ("auto" if r.get("timestamp_source") == "exif" else "review"),
                            }
                        )
                batch.append((int(r["id"]), fields))
            db.bulk_update_fields(batch)
            updated_rows = len(batch)

        return {
            "me_similarity_threshold": new_thresh,
            "updated_rows": updated_rows,
        }

    # --- Export & Undo Endpoints ---

    @app.post("/api/export/preview")
    def export_preview(req: ExportRequest) -> dict[str, Any]:
        target_root = req.dest_root
        if req.in_place and (not target_root or target_root == "sorted"):
            inferred = infer_source_root(state["db"])
            if not inferred:
                raise HTTPException(
                    status_code=400,
                    detail="No scanned source folder found yet. Scan a folder first.",
                )
            target_root = inferred

        try:
            plan = plan_export(
                state["db"],
                target_root,
                state["config"],
                template_override=req.template_override or None,
                image_ids=req.image_ids,
                categories=req.categories,
                in_place=req.in_place,
                include_review=req.include_review,
                include_pending=req.include_pending,
                include_exported=req.include_exported,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        return {
            "total": len(plan),
            "dest_root": str(Path(target_root).resolve()),
            "mode": "move" if req.in_place else (req.mode or state["config"].defaults.export_mode),
            "in_place": req.in_place,
            "sample": [asdict(item) for item in plan[:100]],
        }

    @app.post("/api/export/execute")
    def export_execute(req: ExportRequest) -> dict[str, Any]:
        target_root = req.dest_root
        if req.in_place and (not target_root or target_root == "sorted"):
            inferred = infer_source_root(state["db"])
            if not inferred:
                raise HTTPException(
                    status_code=400,
                    detail="No scanned source folder found yet. Scan a folder first.",
                )
            target_root = inferred

        try:
            res = execute_export(
                state["db"],
                target_root,
                state["config"],
                mode=req.mode,
                template_override=req.template_override or None,
                manifest_dir=state["manifests_dir"],
                image_ids=req.image_ids,
                categories=req.categories,
                in_place=req.in_place,
                include_review=req.include_review,
                include_pending=req.include_pending,
                include_exported=req.include_exported,
                dry_run=False,
                fallback_to_copy=req.fallback_to_copy,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return asdict(res)

    @app.get("/api/export/runs")
    def export_runs() -> dict[str, Any]:
        return {"runs": list_export_runs(state["db"])}

    @app.post("/api/export/undo")
    def export_undo(req: UndoRequest) -> dict[str, Any]:
        try:
            res = undo_export_run(state["db"], run_id=req.run_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return asdict(res)

    return app


app = create_app()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()

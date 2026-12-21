"""Integration tests for the LensLoom FastAPI backend and local web UI endpoints."""

import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from organizer.config import DEFAULT_CONFIG_PATH
from organizer.db import dumps_json_list


def _make_png(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 96), color=color).save(path, format="PNG")
    return path


def test_web_ui_filters_fts_thumbnails_review_calibration_and_export_undo(tmp_path: Path) -> None:
    cfg_copy = tmp_path / "categories.yaml"
    shutil.copy2(DEFAULT_CONFIG_PATH, cfg_copy)

    app = create_app(
        db_path=tmp_path / "data" / "organizer.db",
        config_path=cfg_copy,
        thumbs_dir=tmp_path / "data" / "thumbs",
        manifests_dir=tmp_path / "manifests",
    )
    client = TestClient(app)

    # 1. Dashboard HTML & config endpoints
    home = client.get("/")
    assert home.status_code == 200
    assert "LensLoom" in home.text

    cfg_resp = client.get("/api/config")
    assert cfg_resp.status_code == 200
    assert "quran_hadith" in cfg_resp.json()["categories"]

    # 2. Scan Pass 0 via background API + polling
    photos = tmp_path / "photos"
    p1 = _make_png(photos / "selfie_beach.png", (40, 120, 200))
    p2 = _make_png(photos / "verse_card.png", (200, 180, 100))
    p3 = _make_png(photos / "ambig_meme.png", (90, 90, 90))

    start = client.post("/api/scan/start", json={"folders": [str(photos)], "passes": [0]})
    assert start.status_code == 200

    deadline = time.time() + 10.0
    while time.time() < deadline:
        snap = client.get("/api/scan/status").json()
        if not snap["running"]:
            assert snap["stage"] == "done"
            break
        time.sleep(0.05)

    # Populate ML fields on the 3 ingested images to exercise every UI facet
    db = app.state.lensloom["db"]
    r1 = db.get_by_path(p1.resolve())
    r2 = db.get_by_path(p2.resolve())
    r3 = db.get_by_path(p3.resolve())
    assert r1 and r2 and r3

    db.update_image(
        int(r1["id"]),
        location_country="Bangladesh",
        location_city="Cox's Bazar",
        location_source="exif",
        event_id="2026-12 · Cox's Bazar",
        face_count=2,
        has_me=1,
        me_similarity=0.58,
        social_tag="group_with_me",
        people_tags_json=dumps_json_list(["Alice"]),
        scene_tags_json=dumps_json_list(["outdoor", "travel"]),
        pred_label="me",
        confidence=0.93,
        status="auto",
    )
    db.update_image(
        int(r2["id"]),
        ocr_text="Surah Al-Fatiha بسم الله",
        pred_label="quran_hadith",
        confidence=0.95,
        reason="Arabic Quran verse",
        status="auto",
    )
    db.update_image(
        int(r3["id"]),
        face_count=1,
        has_me=0,
        me_similarity=0.40,
        social_tag="others_only",
        pred_label="memes",
        confidence=0.55,
        reason="Low-confidence reaction caption",
        status="review",
    )

    # 3. Filters summary & multi-facet queries + FTS5 search
    filters = client.get("/api/filters").json()
    assert filters["total_images"] == 3
    assert filters["review_count"] == 1

    res_me = client.get(
        "/api/images",
        params={"category": "me", "city": "Cox's Bazar", "person": "Alice", "scene_tag": "travel"},
    ).json()
    assert res_me["total"] == 1
    assert res_me["items"][0]["id"] == r1["id"]

    res_fts = client.get("/api/images", params={"q": "Surah"}).json()
    assert res_fts["total"] == 1
    assert res_fts["items"][0]["id"] == r2["id"]

    # 4. Thumbnail & full-file serving
    thumb = client.get(f"/api/images/{r1['id']}/thumb")
    assert thumb.status_code == 200
    assert thumb.headers["content-type"].startswith("image/jpeg")
    assert len(thumb.content) > 100

    full = client.get(f"/api/images/{r1['id']}/file")
    assert full.status_code == 200

    # 5. Review Queue & manual override (always wins)
    rev = client.get("/api/images", params={"review_queue": "true"}).json()
    assert rev["total"] == 1
    assert rev["items"][0]["id"] == r3["id"]

    patched = client.patch(
        f"/api/images/{r3['id']}/label",
        json={"manual_label": "quotes"},
    )
    assert patched.status_code == 200
    assert patched.json()["effective_label"] == "quotes"
    assert patched.json()["status"] == "auto"
    assert client.get("/api/images", params={"review_queue": "true"}).json()["total"] == 0

    # 6. Face Calibration endpoint + threshold update
    cal = client.get("/api/calibration").json()
    assert len(cal["items"]) == 2
    assert cal["items"][0]["me_similarity"] == 0.58

    upd = client.post(
        "/api/calibration/threshold",
        json={
            "me_similarity_threshold": 0.38,
            "persist_to_yaml": True,
            "reapply_to_db": True,
        },
    )
    assert upd.status_code == 200
    assert upd.json()["updated_rows"] == 2
    assert db.get_by_id(int(r3["id"]))["has_me"] == 1
    # Manual override on r3 must STILL win even after calibration reapply!
    assert db.get_by_id(int(r3["id"]))["manual_label"] == "quotes"

    # 7. Export Preview -> Execute -> Runs -> Undo
    export_dest = tmp_path / "sorted_out"
    prev = client.post(
        "/api/export/preview",
        json={"dest_root": str(export_dest), "mode": "hardlink"},
    ).json()
    assert prev["total"] == 3
    assert not export_dest.exists()

    exe = client.post(
        "/api/export/execute",
        json={"dest_root": str(export_dest), "mode": "hardlink"},
    ).json()
    assert exe["exported"] == 3
    assert exe["run_id"] == 1
    assert len(client.get("/api/export/runs").json()["runs"]) == 1

    undo = client.post("/api/export/undo", json={}).json()
    assert undo["run_id"] == 1
    assert undo["removed_links_or_copies"] == 3
    assert p1.is_file() and p2.is_file() and p3.is_file()

    # 8. In-place organize right inside `photos` + top-bar active_undo_run + Undo
    in_place_prev = client.post(
        "/api/export/preview",
        json={"dest_root": str(photos), "in_place": True},
    ).json()
    assert in_place_prev["total"] == 3
    assert in_place_prev["mode"] == "move"

    in_place_run = client.post(
        "/api/export/execute",
        json={"dest_root": str(photos), "in_place": True},
    ).json()
    assert in_place_run["exported"] == 3
    assert not p1.exists()

    # Filters endpoint exposes active_undo_run for the top-bar Undo button
    f_after = client.get("/api/filters").json()
    assert f_after["active_undo_run"] is not None
    assert f_after["active_undo_run"]["id"] == in_place_run["run_id"]

    # Undo restores every file back into `photos/`
    undo2 = client.post("/api/export/undo", json={}).json()
    assert undo2["restored"] == 3
    assert p1.is_file() and p2.is_file() and p3.is_file()
    assert client.get("/api/filters").json()["active_undo_run"] is None

"""Unit & integration tests for organizer.exporter (templates, modes, manifest, undo)."""

import json
from pathlib import Path

import pytest
from PIL import Image

from organizer.config import load_config
from organizer.db import Database
from organizer.exporter import (
    execute_export,
    infer_source_root,
    list_export_runs,
    plan_export,
    sanitize_path_segment,
    undo_export_run,
)


def _create_image(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="PNG")
    return path


def test_path_sanitization_handles_windows_illegal_and_reserved_names() -> None:
    assert sanitize_path_segment("Cox's Bazar: <Beach>?*") == "Cox's Bazar_ _Beach_"
    assert sanitize_path_segment("2026-12 · Dhaka.") == "2026-12 - Dhaka"
    assert sanitize_path_segment("CON") == "_CON"
    assert sanitize_path_segment("   ") == "Unknown"


def test_dry_run_preview_templates_and_collision_handling(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    cfg = load_config()
    dest = tmp_path / "sorted"

    # Two distinct folders both have IMG_0001.png -> must NOT collide!
    p1 = _create_image(tmp_path / "cam_a" / "IMG_0001.png", (10, 20, 30))
    p2 = _create_image(tmp_path / "cam_b" / "IMG_0001.png", (40, 50, 60))
    p3 = _create_image(tmp_path / "notes" / "slide.png", (70, 80, 90))

    db.upsert_image(
        {
            "file_path": str(p1),
            "sha256": "aaaa1111bbbb2222",
            "year_month": "2026-12",
            "location_city": "Cox's Bazar",
            "pred_label": "me",
            "status": "auto",
        }
    )
    db.upsert_image(
        {
            "file_path": str(p2),
            "sha256": "cccc3333dddd4444",
            "year_month": "2026-12",
            "location_city": "Cox's Bazar",
            "pred_label": "me",
            "status": "auto",
        }
    )
    db.upsert_image(
        {
            "file_path": str(p3),
            "sha256": "eeee5555ffff6666",
            "year_month": "2026-11",
            "pred_label": "prompts",
            "status": "review",  # excluded from default export unless include_review=True
        }
    )

    plan = plan_export(db, dest, cfg)
    assert len(plan) == 2
    dest_paths = {Path(item.dest_path) for item in plan}
    assert len(dest_paths) == 2
    assert any(p.name == "IMG_0001.png" for p in dest_paths)
    assert any(p.name == "IMG_0001_cccc3333.png" for p in dest_paths)
    # Template for 'me' is {primary}/{year}/{location_city}
    assert all(p.parent == (dest / "me" / "2026" / "Cox's Bazar").resolve() for p in dest_paths)

    # Dry-run creates zero files on disk
    dry = execute_export(db, dest, cfg, dry_run=True)
    assert dry.dry_run is True
    assert dry.exported == 2
    assert not dest.exists()

    # Including review adds the 3rd file under prompts/2026-11
    with_review = plan_export(db, dest, cfg, include_review=True)
    assert len(with_review) == 3

    # Anime uses {primary}/{anime_title} by default!
    p4 = _create_image(tmp_path / "anime" / "ep1.png", (250, 120, 180))
    db.upsert_image(
        {
            "file_path": str(p4),
            "sha256": "1111222233334444",
            "year_month": "2026-12",
            "pred_label": "anime",
            "anime_title": "Wistoria: Wand and Sword",
            "status": "auto",
        }
    )
    anime_plan = plan_export(db, dest, cfg, categories=["anime"])
    assert len(anime_plan) == 1
    assert Path(anime_plan[0].dest_path).parent == (dest / "anime" / "Wistoria_ Wand and Sword").resolve()

    # Games use {primary}/{game_title} by default!
    p5 = _create_image(tmp_path / "games" / "zelda.png", (120, 220, 90))
    db.upsert_image(
        {
            "file_path": str(p5),
            "sha256": "5555666677778888",
            "year_month": "2026-12",
            "pred_label": "games",
            "game_title": "The Legend of Zelda: Ocarina of Time",
            "status": "auto",
        }
    )
    game_plan = plan_export(db, dest, cfg, categories=["games"])
    assert len(game_plan) == 1
    assert Path(game_plan[0].dest_path).parent == (dest / "games" / "The Legend of Zelda_ Ocarina of Time").resolve()


def test_hardlink_export_manifest_and_undo_preserves_original(tmp_path: Path) -> None:
    db = Database(tmp_path / "hardlink.db")
    cfg = load_config()
    dest = tmp_path / "sorted"
    manifests = tmp_path / "manifests"

    src = _create_image(tmp_path / "originals" / "selfie.png", (100, 120, 140))
    img_id = db.upsert_image(
        {
            "file_path": str(src),
            "sha256": "1122334455667788",
            "year_month": "2026-12",
            "location_city": "Dhaka",
            "pred_label": "me",
            "status": "auto",
        }
    )

    res = execute_export(
        db,
        dest,
        cfg,
        mode="hardlink",
        manifest_dir=manifests,
    )
    assert res.run_id == 1
    assert res.exported == 1
    assert res.errors == 0
    assert res.manifest_path is not None

    exported_file = Path(res.items[0]["dest_path"])
    assert exported_file.is_file()
    assert src.is_file()
    # Same underlying inode/file index on NTFS/POSIX when hardlink succeeds
    if res.items[0]["mode"] == "hardlink":
        assert src.stat().st_ino == exported_file.stat().st_ino

    # Manifest JSON is valid and lists the item
    manifest_data = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    assert manifest_data["run_id"] == 1
    assert manifest_data["item_count"] == 1

    # DB row status updated to 'exported'
    row_after = db.get_by_id(img_id)
    assert row_after is not None and row_after["status"] == "exported"

    # Undo removes hardlink, prunes empty dirs, restores status='auto', and keeps original!
    undo = undo_export_run(db)
    assert undo.run_id == 1
    assert undo.removed_links_or_copies == 1
    assert undo.errors == 0
    assert not exported_file.exists()
    assert src.is_file()

    row_restored = db.get_by_id(img_id)
    assert row_restored is not None and row_restored["status"] == "auto"

    # Calling undo again raises LookupError (no active runs left)
    with pytest.raises(LookupError):
        undo_export_run(db)


def test_copy_and_move_export_and_full_move_undo(tmp_path: Path) -> None:
    db = Database(tmp_path / "move.db")
    cfg = load_config()
    dest = tmp_path / "sorted"

    src_move = _create_image(tmp_path / "originals" / "receipt.png", (200, 200, 200))
    img_id = db.upsert_image(
        {
            "file_path": str(src_move),
            "sha256": "9988776655443322",
            "year_month": "2026-10",
            "pred_label": "documents_receipts",
            "status": "auto",
        }
    )

    # Test move with custom template override
    res = execute_export(
        db,
        dest,
        cfg,
        mode="move",
        template_override="{primary}/{year_month}",
        manifest_dir=tmp_path / "manifests",
    )
    assert res.exported == 1
    moved_path = Path(res.items[0]["dest_path"])
    assert moved_path.is_file()
    assert not src_move.exists()

    row_moved = db.get_by_id(img_id)
    assert row_moved is not None
    assert Path(row_moved["file_path"]) == moved_path
    assert row_moved["status"] == "exported"

    # Undo moves the file BACK to its original location and restores DB file_path + status
    undo = undo_export_run(db)
    assert undo.restored == 1
    assert undo.errors == 0
    assert src_move.is_file()
    assert not moved_path.exists()

    row_undone = db.get_by_id(img_id)
    assert row_undone is not None
    assert Path(row_undone["file_path"]) == src_move
    assert row_undone["status"] == "auto"

    runs = list_export_runs(db)
    assert len(runs) == 1
    assert runs[0]["undone_at"] is not None


def test_symlink_falls_back_gracefully_when_unsupported_and_copy_works(tmp_path: Path) -> None:
    db = Database(tmp_path / "sym.db")
    cfg = load_config()
    dest = tmp_path / "sorted"

    src = _create_image(tmp_path / "originals" / "art.png", (15, 25, 35))
    db.upsert_image(
        {
            "file_path": str(src),
            "sha256": "abcd1234abcd1234",
            "year_month": "2026-12",
            "pred_label": "wallpapers_art",
            "status": "auto",
        }
    )

    # On Windows without Developer Mode, symlink falls back cleanly to copy when fallback_to_copy=True
    res = execute_export(
        db,
        dest,
        cfg,
        mode="symlink",
        manifest_dir=tmp_path / "manifests",
        fallback_to_copy=True,
    )
    assert res.exported == 1
    assert res.errors == 0
    assert res.items[0]["mode"] in {"symlink", "copy"}

    undo = undo_export_run(db)
    assert undo.removed_links_or_copies == 1
    assert src.is_file()


def test_in_place_same_folder_organize_idempotent_and_full_undo(tmp_path: Path) -> None:
    db = Database(tmp_path / "inplace.db")
    cfg = load_config()
    folder = tmp_path / "Screenshots 1"

    p_game = _create_image(folder / "zelda.png", (100, 220, 80))
    p_anime = _create_image(folder / "wistoria.png", (240, 120, 180))
    p_code = _create_image(folder / "terminal.png", (40, 60, 90))
    # Unrelated image in another folder must NOT be touched by in-place organize of `folder`
    p_other_dir = _create_image(tmp_path / "OtherFolder" / "keep.png", (10, 10, 10))

    id_game = db.upsert_image(
        {
            "file_path": str(p_game),
            "sha256": "1111aaaa",
            "year_month": "2026-12",
            "pred_label": "games",
            "game_title": "Ocarina of Time",
            "status": "auto",
        }
    )
    id_anime = db.upsert_image(
        {
            "file_path": str(p_anime),
            "sha256": "2222bbbb",
            "year_month": "2026-12",
            "pred_label": "anime",
            "anime_title": "Wistoria",
            "status": "auto",
        }
    )
    id_code = db.upsert_image(
        {
            "file_path": str(p_code),
            "sha256": "3333cccc",
            "year_month": "2026-12",
            "pred_label": "code_ui",
            "status": "auto",
        }
    )
    db.upsert_image(
        {
            "file_path": str(p_other_dir),
            "sha256": "4444dddd",
            "year_month": "2026-12",
            "pred_label": "memes",
            "status": "auto",
        }
    )
    db.set_meta("last_scanned_folder", str(folder))
    assert infer_source_root(db) == str(folder.resolve())

    # Organize right inside `folder`!
    res = execute_export(
        db,
        folder,
        cfg,
        in_place=True,
        manifest_dir=tmp_path / "manifests",
    )
    assert res.exported == 3
    assert res.requested_mode == "move"
    assert res.errors == 0

    expected_game = folder / "games" / "Ocarina of Time" / "zelda.png"
    expected_anime = folder / "anime" / "Wistoria" / "wistoria.png"
    expected_code = folder / "code_ui" / "2026-12" / "terminal.png"
    assert expected_game.is_file()
    assert expected_anime.is_file()
    assert expected_code.is_file()
    assert not p_game.exists() and not p_anime.exists() and not p_code.exists()
    # Other folder untouched!
    assert p_other_dir.is_file()

    # Running in-place organize a second time is idempotent (0 files need moving!)
    res2 = execute_export(db, folder, cfg, in_place=True, manifest_dir=tmp_path / "manifests")
    assert res2.exported == 0

    # Undo moves all 3 files back to flat `folder` and deletes all empty subdirs!
    undo = undo_export_run(db)
    assert undo.restored == 3
    assert undo.errors == 0
    assert p_game.is_file() and p_anime.is_file() and p_code.is_file()
    assert not (folder / "games").exists()
    assert not (folder / "anime").exists()
    assert not (folder / "code_ui").exists()
    assert Path(db.get_by_id(id_game)["file_path"]) == p_game
    assert Path(db.get_by_id(id_anime)["file_path"]) == p_anime
    assert Path(db.get_by_id(id_code)["file_path"]) == p_code

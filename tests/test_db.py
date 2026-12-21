"""Unit tests for organizer.db (SQLite WAL schema, FTS5 sync, duplicate lookup)."""

from pathlib import Path

from organizer.db import Database, dumps_json_list, sanitize_fts_query


def test_schema_wal_and_manual_label_precedence(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    with db.connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

    img_id = db.upsert_image(
        {
            "file_path": str(tmp_path / "img1.jpg"),
            "file_size": 1234,
            "mtime": 1700000000.0,
            "sha256": "aaa111",
            "pred_label": "quotes",
            "confidence": 0.65,
            "status": "review",
        }
    )

    rows = db.list_images(category="quotes")
    assert len(rows) == 1
    assert rows[0]["effective_label"] == "quotes"

    # Manual label must always override pred_label.
    db.update_image(img_id, manual_label="quran_hadith", status="auto")
    assert db.list_images(category="quotes") == []
    overridden = db.list_images(category="quran_hadith")
    assert len(overridden) == 1
    assert overridden[0]["effective_label"] == "quran_hadith"
    assert overridden[0]["pred_label"] == "quotes"


def test_fts5_syncs_across_insert_update_delete_and_arabic_text(tmp_path: Path) -> None:
    db = Database(tmp_path / "fts.db")

    img_id = db.upsert_image(
        {
            "file_path": str(tmp_path / "verse.png"),
            "ocr_text": "Surah Al-Fatiha بسم الله الرحمن الرحيم",
            "location_city": "Dhaka",
            "tags_json": dumps_json_list(["quran_hadith"]),
            "scene_tags_json": dumps_json_list(["architecture"]),
            "reason": "Arabic calligraphy with C++ note: ignored",
            "status": "auto",
        }
    )

    # English prefix match
    assert len(db.search_fts("Surah")) == 1
    assert len(db.search_fts("Dhaka")) == 1
    assert len(db.search_fts("architect")) == 1
    # Arabic script match
    assert len(db.search_fts("الرحمن")) == 1
    # Punctuation-heavy query should never throw FTS5 OperationalError
    assert sanitize_fts_query('C++ "unclosed: (test)') != ""
    assert len(db.search_fts('C++ note: "ignored')) == 1

    # Updating row updates FTS5 index (old terms removed, new terms indexed)
    db.update_image(img_id, location_city="Sylhet", ocr_text="Updated tea garden note")
    assert db.search_fts("Dhaka") == []
    assert len(db.search_fts("Sylhet")) == 1
    assert len(db.search_fts("tea garden")) == 1

    # Deleting row cleans up FTS5
    with db.transaction() as conn:
        conn.execute("DELETE FROM images WHERE id = ?", (img_id,))
    assert db.search_fts("Sylhet") == []


def test_find_classified_duplicate_prefers_manual_override(tmp_path: Path) -> None:
    db = Database(tmp_path / "dupes.db")
    db.upsert_image(
        {
            "file_path": str(tmp_path / "a.jpg"),
            "sha256": "deadbeef",
            "pred_label": "memes",
            "confidence": 0.90,
            "status": "auto",
        }
    )
    db.upsert_image(
        {
            "file_path": str(tmp_path / "b.jpg"),
            "sha256": "deadbeef",
            "pred_label": "memes",
            "manual_label": "prompts",
            "confidence": 0.60,
            "status": "auto",
        }
    )

    found = db.find_classified_duplicate("deadbeef", exclude_path=str(tmp_path / "c.jpg"))
    assert found is not None
    assert found["manual_label"] == "prompts"
    assert "deadbeef" in db.get_duplicate_hashes()

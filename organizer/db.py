"""SQLite + FTS5 storage layer for LensLoom.

Manages the ``images`` table, ``images_fts`` full-text search index (synced via
triggers), export manifest tables, exact-duplicate label inheritance, and
safe FTS5 query parsing.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 15000;

CREATE TABLE IF NOT EXISTS images (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path         TEXT    NOT NULL UNIQUE,
    file_name         TEXT    NOT NULL,
    file_size         INTEGER NOT NULL DEFAULT 0,
    mtime             REAL    NOT NULL DEFAULT 0.0,
    width             INTEGER,
    height            INTEGER,

    -- Content & perceptual hashes
    sha256            TEXT,
    phash             TEXT,

    -- Offline EXIF time, GPS & auto-clustering
    taken_at          TEXT,
    timestamp_source  TEXT    NOT NULL DEFAULT 'mtime', -- exif | mtime
    year_month        TEXT,
    gps_lat           REAL,
    gps_lon           REAL,
    location_country  TEXT    NOT NULL DEFAULT 'Unknown',
    location_city     TEXT    NOT NULL DEFAULT 'Unknown',
    location_source   TEXT    NOT NULL DEFAULT 'none',  -- exif | inherited | none
    event_id          TEXT,

    -- Pure-math quality & bursts
    blur_score        REAL,
    is_blurry         INTEGER NOT NULL DEFAULT 0,
    burst_group_id    TEXT,

    -- Pass 1: Offline face analysis
    face_count        INTEGER,
    has_me            INTEGER NOT NULL DEFAULT 0,
    me_similarity     REAL,
    people_tags_json  TEXT    NOT NULL DEFAULT '[]',
    social_tag        TEXT,

    -- Pass 2 & 3: OCR, rules & local VLM
    ocr_text          TEXT    NOT NULL DEFAULT '',
    pred_label        TEXT,
    tags_json         TEXT    NOT NULL DEFAULT '[]',
    scene_tags_json   TEXT    NOT NULL DEFAULT '[]',
    anime_title       TEXT    NOT NULL DEFAULT 'Unknown',
    anime_title_source TEXT   NOT NULL DEFAULT 'none', -- vlm | manual | none
    game_title        TEXT    NOT NULL DEFAULT 'Unknown',
    game_title_source TEXT    NOT NULL DEFAULT 'none', -- vlm | manual | none
    confidence        REAL,
    reason            TEXT    NOT NULL DEFAULT '',

    -- Human override (ALWAYS wins over pred_label)
    manual_label      TEXT,

    -- Pipeline lifecycle
    status            TEXT    NOT NULL DEFAULT 'pending', -- pending | auto | review | exported | error
    error_message     TEXT,
    model_version     TEXT    NOT NULL DEFAULT '',

    created_at        TEXT    NOT NULL,
    updated_at        TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_images_sha256       ON images(sha256);
CREATE INDEX IF NOT EXISTS idx_images_phash        ON images(phash);
CREATE INDEX IF NOT EXISTS idx_images_status       ON images(status);
CREATE INDEX IF NOT EXISTS idx_images_pred_label   ON images(pred_label);
CREATE INDEX IF NOT EXISTS idx_images_manual_label ON images(manual_label);
CREATE INDEX IF NOT EXISTS idx_images_year_month   ON images(year_month);
CREATE INDEX IF NOT EXISTS idx_images_location     ON images(location_country, location_city);
CREATE INDEX IF NOT EXISTS idx_images_event_id     ON images(event_id);
CREATE INDEX IF NOT EXISTS idx_images_burst_group  ON images(burst_group_id);
CREATE INDEX IF NOT EXISTS idx_images_taken_at     ON images(taken_at);
CREATE INDEX IF NOT EXISTS idx_images_anime_title  ON images(anime_title);
CREATE INDEX IF NOT EXISTS idx_images_game_title   ON images(game_title);

-- Full-text search index over OCR text, city, tags, scene tags, anime/game titles, and VLM reason.
CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
    ocr_text,
    location_city,
    tags_json,
    scene_tags_json,
    anime_title,
    game_title,
    reason,
    content='images',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS images_ai AFTER INSERT ON images BEGIN
    INSERT INTO images_fts(rowid, ocr_text, location_city, tags_json, scene_tags_json, anime_title, game_title, reason)
    VALUES (new.id, new.ocr_text, new.location_city, new.tags_json, new.scene_tags_json, new.anime_title, new.game_title, new.reason);
END;

CREATE TRIGGER IF NOT EXISTS images_ad AFTER DELETE ON images BEGIN
    INSERT INTO images_fts(images_fts, rowid, ocr_text, location_city, tags_json, scene_tags_json, anime_title, game_title, reason)
    VALUES ('delete', old.id, old.ocr_text, old.location_city, old.tags_json, old.scene_tags_json, old.anime_title, old.game_title, old.reason);
END;

CREATE TRIGGER IF NOT EXISTS images_au AFTER UPDATE ON images BEGIN
    INSERT INTO images_fts(images_fts, rowid, ocr_text, location_city, tags_json, scene_tags_json, anime_title, game_title, reason)
    VALUES ('delete', old.id, old.ocr_text, old.location_city, old.tags_json, old.scene_tags_json, old.anime_title, old.game_title, old.reason);
    INSERT INTO images_fts(rowid, ocr_text, location_city, tags_json, scene_tags_json, anime_title, game_title, reason)
    VALUES (new.id, new.ocr_text, new.location_city, new.tags_json, new.scene_tags_json, new.anime_title, new.game_title, new.reason);
END;

-- Export manifests for Milestone 5 (reversible hardlink/symlink/copy/move runs).
CREATE TABLE IF NOT EXISTS export_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT    NOT NULL,
    dest_root         TEXT    NOT NULL,
    mode              TEXT    NOT NULL,
    template_override TEXT,
    item_count        INTEGER NOT NULL DEFAULT 0,
    undone_at         TEXT
);

CREATE TABLE IF NOT EXISTS export_items (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES export_runs(id) ON DELETE CASCADE,
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    source_path TEXT    NOT NULL,
    dest_path   TEXT    NOT NULL,
    mode        TEXT    NOT NULL,
    prev_status TEXT    NOT NULL DEFAULT 'auto'
);

CREATE INDEX IF NOT EXISTS idx_export_items_run_id ON export_items(run_id);

-- Lightweight key/value settings store (e.g. last_scanned_folder).
CREATE TABLE IF NOT EXISTS app_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Columns eligible for dynamic update via update_image().
UPDATABLE_COLUMNS: frozenset[str] = frozenset(
    {
        "file_name",
        "file_size",
        "mtime",
        "width",
        "height",
        "sha256",
        "phash",
        "taken_at",
        "timestamp_source",
        "year_month",
        "gps_lat",
        "gps_lon",
        "location_country",
        "location_city",
        "location_source",
        "event_id",
        "blur_score",
        "is_blurry",
        "burst_group_id",
        "face_count",
        "has_me",
        "me_similarity",
        "people_tags_json",
        "social_tag",
        "ocr_text",
        "pred_label",
        "tags_json",
        "scene_tags_json",
        "anime_title",
        "anime_title_source",
        "game_title",
        "game_title_source",
        "confidence",
        "reason",
        "manual_label",
        "status",
        "error_message",
        "model_version",
    }
)

INHERITABLE_FIELDS: tuple[str, ...] = (
    "face_count",
    "has_me",
    "me_similarity",
    "people_tags_json",
    "social_tag",
    "ocr_text",
    "pred_label",
    "tags_json",
    "scene_tags_json",
    "anime_title",
    "anime_title_source",
    "game_title",
    "game_title_source",
    "confidence",
    "reason",
    "manual_label",
    "model_version",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_fts_query(raw_query: str) -> str:
    """Convert arbitrary user text into a safe SQLite FTS5 MATCH expression.

    Splits on whitespace/punctuation and quotes every token with prefix search
    (``"token"*``) so characters like ``C++``, ``:``, ``-``, or unmatched
    quotes never trigger an FTS5 syntax error.
    """
    tokens = re.findall(r"[\w\u0600-\u06FF]+", raw_query, flags=re.UNICODE)
    if not tokens:
        return ""
    escaped = [f'"{tok.replace(chr(34), chr(34) * 2)}"*' for tok in tokens]
    return " AND ".join(escaped)


def dumps_json_list(values: list[str] | tuple[str, ...] | set[str]) -> str:
    unique_sorted = sorted({str(v).strip() for v in values if str(v).strip()})
    return json.dumps(unique_sorted, ensure_ascii=False)


def loads_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return [str(item) for item in parsed] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


class Database:
    """Thread-safe lightweight SQLite wrapper for LensLoom."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.transaction() as conn:
            # Check if upgrading a pre-v1.1.0 DB before running SCHEMA_SQL
            # (so new indexes & FTS5 columns migrate cleanly on existing DBs).
            has_images = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='images'"
            ).fetchone()
            if has_images:
                img_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(images)").fetchall()
                }
                if "anime_title" not in img_cols:
                    conn.execute(
                        "ALTER TABLE images ADD COLUMN anime_title TEXT NOT NULL DEFAULT 'Unknown'"
                    )
                if "anime_title_source" not in img_cols:
                    conn.execute(
                        "ALTER TABLE images ADD COLUMN anime_title_source TEXT NOT NULL DEFAULT 'none'"
                    )
                if "game_title" not in img_cols:
                    conn.execute(
                        "ALTER TABLE images ADD COLUMN game_title TEXT NOT NULL DEFAULT 'Unknown'"
                    )
                if "game_title_source" not in img_cols:
                    conn.execute(
                        "ALTER TABLE images ADD COLUMN game_title_source TEXT NOT NULL DEFAULT 'none'"
                    )

                fts_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(images_fts)").fetchall()
                }
                if fts_cols and ("anime_title" not in fts_cols or "game_title" not in fts_cols):
                    conn.executescript(
                        """
                        DROP TRIGGER IF EXISTS images_ai;
                        DROP TRIGGER IF EXISTS images_ad;
                        DROP TRIGGER IF EXISTS images_au;
                        DROP TABLE IF EXISTS images_fts;
                        """
                    )

            conn.executescript(SCHEMA_SQL)

            # Rebuild FTS5 index if we just migrated it on an existing non-empty DB.
            if has_images:
                conn.execute("INSERT INTO images_fts(images_fts) VALUES('rebuild');")

            # Lightweight idempotent migration for pre-existing Milestone 2-4 DBs.
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(export_items)").fetchall()
            }
            if "prev_status" not in cols:
                conn.execute(
                    "ALTER TABLE export_items ADD COLUMN prev_status TEXT NOT NULL DEFAULT 'auto'"
                )

    def get_by_path(self, file_path: str | Path) -> dict[str, Any] | None:
        normalized = str(Path(file_path))
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM images WHERE file_path = ?",
                (normalized,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_by_id(self, image_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM images WHERE id = ?",
                (image_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def find_classified_duplicate(
        self, sha256: str, exclude_path: str | None = None
    ) -> dict[str, Any] | None:
        """Return an already-classified record sharing the exact ``sha256``."""
        if not sha256:
            return None
        query = """
            SELECT * FROM images
            WHERE sha256 = ?
              AND (manual_label IS NOT NULL OR pred_label IS NOT NULL)
              AND status IN ('auto', 'review', 'exported')
        """
        params: list[Any] = [sha256]
        if exclude_path is not None:
            query += " AND file_path != ?"
            params.append(exclude_path)
        query += " ORDER BY (manual_label IS NOT NULL) DESC, confidence DESC, id ASC LIMIT 1"

        with self.connect() as conn:
            row = conn.execute(query, params).fetchone()
            return dict(row) if row is not None else None

    def upsert_image(self, record: dict[str, Any]) -> int:
        """Insert or update an image row keyed by ``file_path``."""
        if "file_path" not in record:
            raise ValueError("record must contain 'file_path'")

        now = utc_now_iso()
        data = {k: v for k, v in record.items() if k in UPDATABLE_COLUMNS or k == "file_path"}
        data["file_path"] = str(Path(data["file_path"]))
        data.setdefault("file_name", Path(data["file_path"]).name)
        data["updated_at"] = now

        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM images WHERE file_path = ?",
                (data["file_path"],),
            ).fetchone()

            if existing is None:
                data["created_at"] = now
                columns = list(data.keys())
                placeholders = ", ".join("?" for _ in columns)
                col_sql = ", ".join(columns)
                cursor = conn.execute(
                    f"INSERT INTO images ({col_sql}) VALUES ({placeholders})",
                    [data[c] for c in columns],
                )
                return int(cursor.lastrowid)

            image_id = int(existing["id"])
            update_cols = [c for c in data.keys() if c != "file_path"]
            set_clause = ", ".join(f"{c} = ?" for c in update_cols)
            conn.execute(
                f"UPDATE images SET {set_clause} WHERE id = ?",
                [data[c] for c in update_cols] + [image_id],
            )
            return image_id

    def update_image(self, image_id: int, **fields: Any) -> None:
        invalid = set(fields.keys()) - UPDATABLE_COLUMNS
        if invalid:
            raise ValueError(f"Unsupported columns for update: {sorted(invalid)}")
        if not fields:
            return
        fields["updated_at"] = utc_now_iso()
        cols = list(fields.keys())
        set_clause = ", ".join(f"{c} = ?" for c in cols)
        with self.transaction() as conn:
            conn.execute(
                f"UPDATE images SET {set_clause} WHERE id = ?",
                [fields[c] for c in cols] + [image_id],
            )

    def bulk_update_fields(self, updates: list[tuple[int, dict[str, Any]]]) -> None:
        """Apply many small per-row updates inside a single SQLite transaction."""
        if not updates:
            return
        now = utc_now_iso()
        with self.transaction() as conn:
            for image_id, fields in updates:
                invalid = set(fields.keys()) - UPDATABLE_COLUMNS
                if invalid:
                    raise ValueError(f"Unsupported columns for update: {sorted(invalid)}")
                if not fields:
                    continue
                payload = dict(fields)
                payload["updated_at"] = now
                cols = list(payload.keys())
                set_clause = ", ".join(f"{c} = ?" for c in cols)
                conn.execute(
                    f"UPDATE images SET {set_clause} WHERE id = ?",
                    [payload[c] for c in cols] + [image_id],
                )

    def list_images(
        self,
        *,
        status: str | None = None,
        statuses: list[str] | None = None,
        category: str | None = None,
        search_query: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query images with optional filters and FTS5 search."""
        joins = ""
        where_clauses: list[str] = []
        params: list[Any] = []

        if search_query and search_query.strip():
            fts_expr = sanitize_fts_query(search_query)
            if not fts_expr:
                return []
            joins = "JOIN images_fts ON images_fts.rowid = images.id"
            where_clauses.append("images_fts MATCH ?")
            params.append(fts_expr)

        if status is not None:
            where_clauses.append("images.status = ?")
            params.append(status)
        elif statuses:
            placeholders = ", ".join("?" for _ in statuses)
            where_clauses.append(f"images.status IN ({placeholders})")
            params.extend(statuses)

        if category is not None:
            where_clauses.append(
                "COALESCE(images.manual_label, images.pred_label, 'uncategorized') = ?"
            )
            params.append(category)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = "LIMIT ? OFFSET ?"
            params.extend([limit, offset])

        sql = f"""
            SELECT images.*,
                   COALESCE(images.manual_label, images.pred_label, 'uncategorized') AS effective_label
            FROM images
            {joins}
            {where_sql}
            ORDER BY COALESCE(images.taken_at, images.created_at) DESC, images.id DESC
            {limit_sql}
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def search_fts(self, query: str, limit: int = 100) -> list[dict[str, Any]]:
        """Convenience wrapper for instant offline FTS5 search."""
        return self.list_images(search_query=query, limit=limit)

    def count_images(self) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM images").fetchone()
            return int(row["cnt"]) if row else 0

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO app_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_duplicate_hashes(self) -> set[str]:
        """Return sha256 values that appear more than once in the catalog."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT sha256 FROM images
                WHERE sha256 IS NOT NULL AND sha256 != ''
                GROUP BY sha256
                HAVING COUNT(*) > 1
                """
            ).fetchall()
            return {str(r["sha256"]) for r in rows}

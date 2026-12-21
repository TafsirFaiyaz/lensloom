"""Safe templated exporter with dry-run preview, manifest logging, and full Undo.

Supports ``hardlink``, ``symlink``, ``copy``, and ``move`` modes driven by
``categories.yaml`` folder templates. Defaults to read-only dry-run preview,
sanitizes paths for Windows NTFS & POSIX safety, prevents filename collisions,
logs every operation to SQLite + JSON manifests, and supports reversing the
most recent (or any specific) export run cleanly.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from organizer.config import (
    DEFAULT_CONFIG_PATH,
    ExportMode,
    OrganizerConfig,
    _validate_template,
    load_config,
)
from organizer.db import Database, utc_now_iso

logger = logging.getLogger(__name__)

# Characters disallowed in Windows/NTFS path segments.
_INVALID_PATH_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RUN_RE = re.compile(r"\s+")

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def sanitize_path_segment(value: str | None, fallback: str = "Unknown") -> str:
    """Sanitize a template variable into a safe cross-platform directory segment."""
    text = str(value or "").strip()
    if not text:
        return fallback
    # Replace middle-dot event separator cleanly with ASCII hyphen for broad FS compatibility.
    text = text.replace("·", "-")
    text = _INVALID_PATH_CHARS_RE.sub("_", text)
    text = _WHITESPACE_RUN_RE.sub(" ", text).strip(" .")
    if not text:
        return fallback
    if text.upper() in _WINDOWS_RESERVED_NAMES:
        text = f"_{text}"
    return text[:96]


def build_template_context(row: dict[str, Any], config: OrganizerConfig) -> dict[str, str]:
    """Build sanitized placeholder values for an image DB row."""
    primary = str(
        row.get("manual_label")
        or row.get("pred_label")
        or config.defaults.fallback_category
    )
    year_month = str(row.get("year_month") or "").strip()
    year = "Unknown"
    month = "Unknown"
    if len(year_month) >= 7 and year_month[4] == "-":
        year = year_month[:4]
        month = year_month[5:7]
    else:
        taken_at = str(row.get("taken_at") or "").strip()
        if len(taken_at) >= 7 and taken_at[4] == "-":
            year = taken_at[:4]
            month = taken_at[5:7]
            year_month = f"{year}-{month}"
        else:
            year_month = "Unknown"

    return {
        "primary": sanitize_path_segment(primary, config.defaults.fallback_category),
        "year": sanitize_path_segment(year, "Unknown"),
        "month": sanitize_path_segment(month, "Unknown"),
        "year_month": sanitize_path_segment(year_month, "Unknown"),
        "location_country": sanitize_path_segment(row.get("location_country"), "Unknown"),
        "location_city": sanitize_path_segment(row.get("location_city"), "Unknown"),
        "event_id": sanitize_path_segment(row.get("event_id"), "No_Event"),
        "social_tag": sanitize_path_segment(row.get("social_tag"), "untagged"),
        "anime_title": sanitize_path_segment(row.get("anime_title"), "Unknown"),
        "game_title": sanitize_path_segment(row.get("game_title"), "Unknown"),
    }


def render_relative_dir(
    row: dict[str, Any],
    config: OrganizerConfig,
    *,
    template_override: str | None = None,
) -> Path:
    """Render a safe relative subdirectory path from ``categories.yaml`` or override."""
    ctx = build_template_context(row, config)
    template = (
        _validate_template(template_override)
        if template_override is not None
        else config.template_for(ctx["primary"])
    )
    rendered = template.format(**ctx)
    parts = [
        sanitize_path_segment(part, "Unknown")
        for part in rendered.replace("\\", "/").split("/")
        if part.strip()
    ]
    if not parts:
        return Path(ctx["primary"])
    return Path(*parts)


@dataclass(frozen=True)
class PlannedExportItem:
    image_id: int
    source_path: str
    dest_path: str
    primary_label: str
    prev_status: str


@dataclass
class ExportRunResult:
    run_id: int | None
    dest_root: str
    requested_mode: str
    dry_run: bool
    exported: int = 0
    skipped: int = 0
    fallback_copies: int = 0
    errors: int = 0
    manifest_path: str | None = None
    items: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class UndoResult:
    run_id: int
    mode: str
    restored: int = 0
    removed_links_or_copies: int = 0
    pruned_dirs: int = 0
    missing_targets: int = 0
    errors: int = 0


def _resolve_unique_dest_path(
    dest_dir: Path,
    file_name: str,
    sha256: str | None,
    claimed: set[Path],
) -> Path:
    """Avoid overwriting existing or already-claimed destination paths."""
    candidate = dest_dir / file_name
    if candidate not in claimed and not candidate.exists():
        claimed.add(candidate)
        return candidate

    stem = Path(file_name).stem
    suffix = Path(file_name).suffix
    short_hash = (sha256 or "")[:8]
    if short_hash:
        hashed = dest_dir / f"{stem}_{short_hash}{suffix}"
        if hashed not in claimed and not hashed.exists():
            claimed.add(hashed)
            return hashed

    counter = 2
    while True:
        numbered = dest_dir / f"{stem}_{counter}{suffix}"
        if numbered not in claimed and not numbered.exists():
            claimed.add(numbered)
            return numbered
        counter += 1


def _select_export_rows(
    db: Database,
    *,
    image_ids: list[int] | None = None,
    categories: list[str] | None = None,
    source_root_scope: Path | None = None,
    include_review: bool = False,
    include_pending: bool = False,
    include_exported: bool = False,
) -> list[dict[str, Any]]:
    rows = db.list_images()
    allowed_statuses = {"auto"}
    if include_review:
        allowed_statuses.add("review")
    if include_pending:
        allowed_statuses.add("pending")
    if include_exported:
        allowed_statuses.add("exported")

    id_filter = set(image_ids) if image_ids is not None else None
    cat_filter = set(categories) if categories is not None else None
    scope_resolved = source_root_scope.resolve() if source_root_scope is not None else None

    selected: list[dict[str, Any]] = []
    for row in rows:
        if row.get("status") == "error":
            continue
        if id_filter is not None and int(row["id"]) not in id_filter:
            continue
        if scope_resolved is not None:
            try:
                if not Path(str(row["file_path"])).resolve().is_relative_to(scope_resolved):
                    continue
            except (OSError, ValueError):
                continue
        if row.get("status") not in allowed_statuses and row.get("manual_label") is None:
            continue
        eff = str(row.get("effective_label") or "uncategorized")
        if cat_filter is not None and eff not in cat_filter:
            continue
        selected.append(row)

    selected.sort(key=lambda r: int(r["id"]))
    return selected


def infer_source_root(db: Database) -> str | None:
    """Return the active scanned source folder for in-place organization."""
    saved = db.get_meta("last_scanned_folder")
    if saved and Path(saved).is_dir():
        return str(Path(saved).resolve())

    rows = [r for r in db.list_images() if r.get("status") != "error"]
    if not rows:
        return None

    parents = [Path(str(r["file_path"])).resolve().parent for r in rows]
    # Group by drive/anchor so Windows multi-drive catalogs never crash commonpath().
    by_anchor: dict[str, list[Path]] = {}
    for p in parents:
        by_anchor.setdefault(p.anchor.lower(), []).append(p)
    largest_group = max(by_anchor.values(), key=len)
    try:
        common = Path(os.path.commonpath([str(p) for p in largest_group]))
        if common.is_dir():
            return str(common)
    except ValueError:
        pass
    return str(largest_group[0])


def plan_export(
    db: Database,
    dest_root: str | Path,
    config: OrganizerConfig | None = None,
    *,
    template_override: str | None = None,
    image_ids: list[int] | None = None,
    categories: list[str] | None = None,
    in_place: bool = False,
    include_review: bool = False,
    include_pending: bool = False,
    include_exported: bool = False,
) -> list[PlannedExportItem]:
    """Compute a read-only dry-run export plan with collision-free destination paths."""
    cfg = config or load_config()
    root_resolved = Path(dest_root).resolve()

    if template_override is not None:
        _validate_template(template_override)

    rows = _select_export_rows(
        db,
        image_ids=image_ids,
        categories=categories,
        source_root_scope=root_resolved if in_place else None,
        include_review=include_review,
        include_pending=include_pending,
        include_exported=include_exported or in_place,
    )

    claimed: set[Path] = set()
    plan: list[PlannedExportItem] = []

    for row in rows:
        src = Path(str(row["file_path"]))
        rel_dir = render_relative_dir(row, cfg, template_override=template_override)
        dest_dir = (root_resolved / rel_dir).resolve()
        if not dest_dir.is_relative_to(root_resolved):
            raise ValueError(f"Export path escaped destination root: {dest_dir}")

        safe_name = sanitize_path_segment(src.stem, "image") + src.suffix.lower()
        target_exact = (dest_dir / safe_name).resolve()
        # In-place idempotency: if the file is already at its exact target path, skip it.
        if in_place and src.resolve() == target_exact:
            claimed.add(target_exact)
            continue

        dest_path = _resolve_unique_dest_path(
            dest_dir,
            safe_name,
            row.get("sha256"),
            claimed,
        )
        eff = str(row.get("effective_label") or cfg.defaults.fallback_category)
        plan.append(
            PlannedExportItem(
                image_id=int(row["id"]),
                source_path=str(src),
                dest_path=str(dest_path),
                primary_label=eff,
                prev_status=str(row.get("status") or "auto"),
            )
        )

    return plan


def _transfer_file(
    src: Path,
    dst: Path,
    mode: ExportMode,
    *,
    fallback_to_copy: bool = True,
) -> tuple[str, bool]:
    """Transfer one file safely and return ``(actual_mode_used, used_fallback)``."""
    dst.parent.mkdir(parents=True, exist_ok=True)

    if mode == "hardlink":
        try:
            os.link(src, dst)
            return ("hardlink", False)
        except OSError as exc:
            if not fallback_to_copy:
                raise
            logger.warning(
                "Hardlink failed (%s -> %s: %s); falling back to copy.",
                src,
                dst,
                exc,
            )
            shutil.copy2(src, dst)
            return ("copy", True)

    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return ("symlink", False)
        except OSError as exc:
            if not fallback_to_copy:
                raise
            logger.warning(
                "Symlink failed (%s -> %s: %s); falling back to copy.",
                src,
                dst,
                exc,
            )
            shutil.copy2(src, dst)
            return ("copy", True)

    if mode == "copy":
        shutil.copy2(src, dst)
        return ("copy", False)

    if mode == "move":
        shutil.move(str(src), str(dst))
        return ("move", False)

    raise ValueError(f"Unsupported export mode: {mode!r}")


def execute_export(
    db: Database,
    dest_root: str | Path,
    config: OrganizerConfig | None = None,
    *,
    mode: ExportMode | None = None,
    template_override: str | None = None,
    manifest_dir: str | Path | None = "manifests",
    image_ids: list[int] | None = None,
    categories: list[str] | None = None,
    in_place: bool = False,
    include_review: bool = False,
    include_pending: bool = False,
    include_exported: bool = False,
    dry_run: bool = False,
    fallback_to_copy: bool = True,
) -> ExportRunResult:
    """Execute (or preview via ``dry_run=True``) an export/in-place organize run."""
    cfg = config or load_config()
    chosen_mode: ExportMode = "move" if in_place else (mode or cfg.defaults.export_mode)
    dest_path_root = Path(dest_root).resolve()

    plan = plan_export(
        db,
        dest_path_root,
        cfg,
        template_override=template_override,
        image_ids=image_ids,
        categories=categories,
        in_place=in_place,
        include_review=include_review,
        include_pending=include_pending,
        include_exported=include_exported,
    )

    if dry_run:
        return ExportRunResult(
            run_id=None,
            dest_root=str(dest_path_root),
            requested_mode=chosen_mode,
            dry_run=True,
            exported=len(plan),
            items=[asdict(item) for item in plan],
        )

    result = ExportRunResult(
        run_id=None,
        dest_root=str(dest_path_root),
        requested_mode=chosen_mode,
        dry_run=False,
    )
    if not plan:
        return result

    created_at = utc_now_iso()
    transferred_records: list[dict[str, Any]] = []

    for planned in plan:
        src = Path(planned.source_path)
        dst = Path(planned.dest_path)
        if not src.exists():
            logger.warning("Export skipped missing source file: %s", src)
            result.skipped += 1
            continue
        if src.resolve() == dst.resolve():
            result.skipped += 1
            continue

        try:
            actual_mode, used_fallback = _transfer_file(
                src,
                dst,
                chosen_mode,
                fallback_to_copy=fallback_to_copy,
            )
            if in_place and actual_mode == "move":
                _prune_empty_parents(src, dest_path_root)
        except OSError as exc:
            logger.error("Failed to export %s -> %s: %s", src, dst, exc)
            result.errors += 1
            continue

        if used_fallback:
            result.fallback_copies += 1
        result.exported += 1
        transferred_records.append(
            {
                "image_id": planned.image_id,
                "source_path": str(src),
                "dest_path": str(dst),
                "mode": actual_mode,
                "prev_status": planned.prev_status,
                "primary_label": planned.primary_label,
            }
        )

    if not transferred_records:
        return result

    # Persist run + items atomically in SQLite and mark exported rows.
    with db.transaction() as conn:
        cur = conn.execute(
            """
            INSERT INTO export_runs (created_at, dest_root, mode, template_override, item_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                created_at,
                str(dest_path_root),
                chosen_mode,
                template_override,
                len(transferred_records),
            ),
        )
        run_id = int(cur.lastrowid)

        now = utc_now_iso()
        for rec in transferred_records:
            conn.execute(
                """
                INSERT INTO export_items (run_id, image_id, source_path, dest_path, mode, prev_status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    rec["image_id"],
                    rec["source_path"],
                    rec["dest_path"],
                    rec["mode"],
                    rec["prev_status"],
                ),
            )
            if rec["mode"] == "move":
                conn.execute(
                    "UPDATE images SET file_path = ?, status = 'exported', updated_at = ? WHERE id = ?",
                    (rec["dest_path"], now, rec["image_id"]),
                )
            else:
                conn.execute(
                    "UPDATE images SET status = 'exported', updated_at = ? WHERE id = ?",
                    (now, rec["image_id"]),
                )

    result.run_id = run_id
    result.items = transferred_records

    # Also write a human-readable JSON manifest log (gitignored under manifests/).
    if manifest_dir is not None:
        m_dir = Path(manifest_dir)
        m_dir.mkdir(parents=True, exist_ok=True)
        stamp = created_at.replace(":", "-")
        manifest_file = m_dir / f"export_run_{run_id:04d}_{stamp}.json"
        manifest_payload = {
            "run_id": run_id,
            "created_at": created_at,
            "dest_root": str(dest_path_root),
            "requested_mode": chosen_mode,
            "template_override": template_override,
            "item_count": len(transferred_records),
            "items": transferred_records,
        }
        manifest_file.write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        result.manifest_path = str(manifest_file)

    return result


def list_export_runs(db: Database, *, include_undone: bool = True) -> list[dict[str, Any]]:
    """Return export history ordered newest-first."""
    where = "" if include_undone else "WHERE undone_at IS NULL"
    with db.connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM export_runs {where} ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def _prune_empty_parents(path: Path, stop_root: Path) -> int:
    pruned = 0
    current = path.parent
    stop = stop_root.resolve()
    while current.resolve() != stop and current.resolve().is_relative_to(stop):
        try:
            current.rmdir()
            pruned += 1
            current = current.parent
        except OSError:
            break
    return pruned


def undo_export_run(db: Database, run_id: int | None = None) -> UndoResult:
    """Undo the specified export run, or the latest active run if ``run_id`` is ``None``."""
    with db.connect() as conn:
        if run_id is None:
            run_row = conn.execute(
                "SELECT * FROM export_runs WHERE undone_at IS NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
        else:
            run_row = conn.execute(
                "SELECT * FROM export_runs WHERE id = ?",
                (run_id,),
            ).fetchone()

        if run_row is None:
            raise LookupError("No active export run found to undo.")
        if run_row["undone_at"] is not None:
            raise ValueError(f"Export run #{run_row['id']} has already been undone.")

        target_run_id = int(run_row["id"])
        dest_root = Path(str(run_row["dest_root"])).resolve()
        run_mode = str(run_row["mode"])

        items = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM export_items WHERE run_id = ? ORDER BY id DESC",
                (target_run_id,),
            ).fetchall()
        ]

    undo = UndoResult(run_id=target_run_id, mode=run_mode)
    now = utc_now_iso()

    with db.transaction() as conn:
        for item in items:
            src = Path(str(item["source_path"]))
            dst = Path(str(item["dest_path"]))
            item_mode = str(item["mode"])
            prev_status = str(item.get("prev_status") or "auto")
            image_id = int(item["image_id"])

            if item_mode == "move":
                if not dst.exists():
                    undo.missing_targets += 1
                    continue
                if src.exists():
                    logger.error(
                        "Cannot undo move %s -> %s because original path already exists.",
                        dst,
                        src,
                    )
                    undo.errors += 1
                    continue
                try:
                    src.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst), str(src))
                    conn.execute(
                        "UPDATE images SET file_path = ?, status = ?, updated_at = ? WHERE id = ?",
                        (str(src), prev_status, now, image_id),
                    )
                    undo.restored += 1
                    undo.pruned_dirs += _prune_empty_parents(dst, dest_root)
                except OSError as exc:
                    logger.error("Failed to undo move %s -> %s: %s", dst, src, exc)
                    undo.errors += 1
            else:
                # hardlink | symlink | copy: remove exported artifact while keeping original intact.
                if not dst.exists() and not dst.is_symlink():
                    undo.missing_targets += 1
                    conn.execute(
                        "UPDATE images SET status = ?, updated_at = ? WHERE id = ?",
                        (prev_status, now, image_id),
                    )
                    continue
                if not src.exists():
                    logger.error(
                        "Refusing to delete %s during undo because original source %s is missing!",
                        dst,
                        src,
                    )
                    undo.errors += 1
                    continue
                try:
                    dst.unlink()
                    conn.execute(
                        "UPDATE images SET status = ?, updated_at = ? WHERE id = ?",
                        (prev_status, now, image_id),
                    )
                    undo.removed_links_or_copies += 1
                    undo.pruned_dirs += _prune_empty_parents(dst, dest_root)
                except OSError as exc:
                    logger.error("Failed to remove exported file %s: %s", dst, exc)
                    undo.errors += 1

        if undo.errors == 0:
            conn.execute(
                "UPDATE export_runs SET undone_at = ? WHERE id = ?",
                (now, target_run_id),
            )

    return undo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LensLoom safe templated exporter & undo CLI."
    )
    parser.add_argument("--db", default="data/organizer.db", help="Path to SQLite database.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to categories.yaml.")
    parser.add_argument("--dest", default="sorted", help="Destination root folder (default: sorted/).")
    parser.add_argument(
        "--mode",
        choices=["hardlink", "symlink", "copy", "move"],
        default=None,
        help="Export mode (defaults to categories.yaml setting).",
    )
    parser.add_argument("--template", default=None, help="Optional folder template override.")
    parser.add_argument("--dry-run", action="store_true", help="Preview paths without writing files.")
    parser.add_argument("--include-review", action="store_true", help="Include items in Review Queue.")
    parser.add_argument("--undo", action="store_true", help="Undo the most recent export run.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    db = Database(args.db)

    if args.undo:
        res = undo_export_run(db)
        print(
            f"Undid export run #{res.run_id} ({res.mode}): "
            f"removed={res.removed_links_or_copies}, restored={res.restored}, "
            f"pruned_dirs={res.pruned_dirs}, errors={res.errors}"
        )
        return 0 if res.errors == 0 else 1

    cfg = load_config(args.config)
    res = execute_export(
        db,
        args.dest,
        cfg,
        mode=args.mode,
        template_override=args.template,
        include_review=args.include_review,
        dry_run=args.dry_run,
    )
    if res.dry_run:
        print(f"Dry-run preview ({res.exported} files -> {res.dest_root}):")
        for item in res.items[:25]:
            print(f"  {item['source_path']}  ->  {item['dest_path']}")
        if len(res.items) > 25:
            print(f"  ... and {len(res.items) - 25} more.")
    else:
        print(
            f"Export run #{res.run_id} complete ({res.requested_mode}): "
            f"exported={res.exported}, fallback_copies={res.fallback_copies}, "
            f"skipped={res.skipped}, errors={res.errors}, manifest={res.manifest_path}"
        )
    return 0 if res.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

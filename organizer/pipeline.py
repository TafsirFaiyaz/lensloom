"""Sequential, 8 GB VRAM-safe multi-pass classification orchestrator + CLI.

Runs Pass 0 (CPU ingest/EXIF/geo/blur/pHash) -> Pass 1 (InsightFace -> unload)
-> Pass 2 (EasyOCR + fast rules -> unload) -> Pass 3 (Ollama qwen2.5vl:3b ->
unload) strictly one model at a time, with per-image SQLite checkpointing so
interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from organizer.config import DEFAULT_CONFIG_PATH, OrganizerConfig, load_config
from organizer.db import Database
from organizer.faces import FaceDetectorBackend, Pass1Summary, release_gpu_memory, run_pass1
from organizer.ingest import IngestSummary, ingest_folders
from organizer.ocr import OcrBackend, Pass2Summary, run_pass2
from organizer.vlm import Pass3Summary, VlmBackend, run_pass3

logger = logging.getLogger(__name__)

# Stage-aware progress callback: (stage_name, current_step, total_steps, message)
PipelineProgressCallback = Callable[[str, int, int, str], None]


@dataclass
class PipelineSummary:
    passes_run: list[int] = field(default_factory=list)
    pass0: IngestSummary | None = None
    pass1: Pass1Summary | None = None
    pass2: Pass2Summary | None = None
    pass3: Pass3Summary | None = None


def run_pipeline(
    folders: list[str | Path],
    db: Database,
    config: OrganizerConfig | None = None,
    *,
    passes: tuple[int, ...] = (0, 1, 2, 3),
    me_refs_dir: str | Path = "data/me_refs",
    people_refs_dir: str | Path = "data/people_refs",
    face_cache_path: str | Path | None = "data/face_profiles.npz",
    use_gpu: bool = True,
    force: bool = False,
    face_backend: FaceDetectorBackend | None = None,
    ocr_backend: OcrBackend | None = None,
    vlm_backend: VlmBackend | None = None,
    progress_cb: PipelineProgressCallback | None = None,
) -> PipelineSummary:
    """Execute selected passes sequentially with explicit VRAM cleanup between passes."""
    cfg = config or load_config()
    ordered_passes = tuple(sorted(set(p for p in passes if p in (0, 1, 2, 3))))
    summary = PipelineSummary(passes_run=list(ordered_passes))

    def _stage_cb(stage: str):
        if progress_cb is None:
            return None
        return lambda cur, tot, msg: progress_cb(stage, cur, tot, msg)

    if 0 in ordered_passes and folders:
        logger.info("=== Pass 0: Ingest, EXIF/Geo, Hashing & Quality (CPU) ===")
        summary.pass0 = ingest_folders(
            folders,
            db,
            cfg,
            progress_cb=_stage_cb("pass0_ingest"),
        )

    if 1 in ordered_passes:
        logger.info("=== Pass 1: Offline Face Enrollment & Matching ===")
        try:
            summary.pass1 = run_pass1(
                db,
                cfg,
                me_refs_dir=me_refs_dir,
                people_refs_dir=people_refs_dir,
                cache_path=face_cache_path,
                use_gpu=use_gpu,
                force=force,
                backend=face_backend,
                progress_cb=_stage_cb("pass1_faces"),
            )
        finally:
            # Hard VRAM barrier before Pass 2 loads PyTorch EasyOCR.
            release_gpu_memory()

    if 2 in ordered_passes:
        logger.info("=== Pass 2: Multilingual OCR & Fast Rules ===")
        try:
            summary.pass2 = run_pass2(
                db,
                cfg,
                use_gpu=use_gpu,
                force=force,
                backend=ocr_backend,
                progress_cb=_stage_cb("pass2_ocr"),
            )
        finally:
            # Hard VRAM barrier before Pass 3 loads Ollama qwen2.5vl:3b.
            release_gpu_memory()

    if 3 in ordered_passes:
        logger.info("=== Pass 3: Local VLM Classification & Scene Tagging (Ollama) ===")
        try:
            summary.pass3 = run_pass3(
                db,
                cfg,
                force=force,
                backend=vlm_backend,
                progress_cb=_stage_cb("pass3_vlm"),
            )
        finally:
            release_gpu_memory()

    return summary


def _parse_passes(raw: str) -> tuple[int, ...]:
    parsed: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val not in (0, 1, 2, 3):
            raise ValueError(f"Invalid pass number: {val}. Must be in 0,1,2,3.")
        parsed.append(val)
    return tuple(sorted(set(parsed)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LensLoom sequential 8 GB VRAM-safe multi-pass classification pipeline."
    )
    parser.add_argument(
        "folders",
        nargs="*",
        help="Read-only source folders to scan in Pass 0 (optional when resuming Passes 1-3).",
    )
    parser.add_argument("--db", default="data/organizer.db", help="Path to SQLite database.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to categories.yaml.")
    parser.add_argument("--me-refs", default="data/me_refs", help="Folder with your reference selfies.")
    parser.add_argument("--people-refs", default="data/people_refs", help="Named people reference folders.")
    parser.add_argument(
        "--passes",
        default="0,1,2,3",
        help="Comma-separated passes to execute in order (default: 0,1,2,3).",
    )
    parser.add_argument("--skip-vlm", action="store_true", help="Shortcut to omit Pass 3 (Ollama VLM).")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution for Passes 1 & 2.")
    parser.add_argument("--force", action="store_true", help="Re-run passes on already processed items.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    db = Database(args.db)

    passes = _parse_passes(args.passes)
    if args.skip_vlm:
        passes = tuple(p for p in passes if p != 3)

    summary = run_pipeline(
        args.folders,
        db,
        cfg,
        passes=passes,
        me_refs_dir=args.me_refs,
        people_refs_dir=args.people_refs,
        use_gpu=not args.cpu,
        force=args.force,
    )

    print(f"Pipeline complete (passes={summary.passes_run}):")
    if summary.pass0:
        print(f"  Pass 0: scanned={summary.pass0.scanned}, ingested={summary.pass0.ingested}, errors={summary.pass0.errors}")
    if summary.pass1:
        print(f"  Pass 1: processed={summary.pass1.processed}, me={summary.pass1.me_matches}, others={summary.pass1.others_matches}")
    if summary.pass2:
        print(f"  Pass 2: processed={summary.pass2.processed}, rule_resolved={summary.pass2.rule_resolved}, needs_vlm={summary.pass2.needs_vlm}")
    if summary.pass3:
        if summary.pass3.ollama_unavailable:
            print(f"  Pass 3: SKIPPED ({summary.pass3.message})")
        else:
            print(
                f"  Pass 3: classified={summary.pass3.classified}, scene_tagged={summary.pass3.scene_tagged}, "
                f"anime_identified={summary.pass3.anime_identified}, games_identified={summary.pass3.games_identified}, "
                f"auto={summary.pass3.auto_resolved}, review={summary.pass3.sent_to_review}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

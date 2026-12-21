"""Pass 1: 100% offline face enrollment, matching, social tagging & calibration.

Uses InsightFace (``buffalo_l`` / ``buffalo_s``) on CUDA or CPU and explicitly
releases ONNX Runtime sessions and GPU memory when closed so 8 GB VRAM stays
safe before Pass 2 (EasyOCR) and Pass 3 (Ollama VLM).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from organizer.config import DEFAULT_CONFIG_PATH, OrganizerConfig, load_config
from organizer.db import Database, dumps_json_list
from organizer.ingest import SUPPORTED_EXTENSIONS, register_heif_support

logger = logging.getLogger(__name__)

MIN_FACE_PIXEL_SIDE = 28


@dataclass(frozen=True)
class DetectedFace:
    """Single face detection normalized from InsightFace or a test backend."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    det_score: float
    embedding: np.ndarray  # 1D float32 embedding vector

    @property
    def width(self) -> float:
        return max(0.0, float(self.bbox[2] - self.bbox[0]))

    @property
    def height(self) -> float:
        return max(0.0, float(self.bbox[3] - self.bbox[1]))

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def min_side(self) -> float:
        return min(self.width, self.height)


class FaceDetectorBackend(Protocol):
    """Protocol for pluggable face detection + embedding backends."""

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        ...

    def close(self) -> None:
        ...


@dataclass(frozen=True)
class FaceProfile:
    """Averaged L2-normalized embedding centroid for one enrolled identity."""

    name: str
    embedding: np.ndarray
    sample_count: int
    skipped_files: tuple[str, ...] = ()


@dataclass
class EnrolledProfiles:
    """Collection of enrolled identities (``me`` + optional named people)."""

    me: FaceProfile | None = None
    people: dict[str, FaceProfile] = field(default_factory=dict)


@dataclass(frozen=True)
class FaceAnalysisResult:
    face_count: int
    has_me: bool
    me_similarity: float | None
    people_tags: list[str]
    social_tag: str
    pred_label: str | None
    tags: list[str]
    confidence: float | None
    reason: str
    needs_downstream: bool


@dataclass
class Pass1Summary:
    processed: int = 0
    skipped: int = 0
    errors: int = 0
    me_matches: int = 0
    others_matches: int = 0
    no_faces: int = 0
    enrolled_me_samples: int = 0
    enrolled_people_count: int = 0


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm face embedding")
    return arr / norm


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def load_image_bgr(file_path: Path) -> np.ndarray:
    """Load an image read-only with EXIF orientation applied and return BGR uint8."""
    register_heif_support()
    with Image.open(file_path) as raw:
        img = ImageOps.exif_transpose(raw) or raw
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    # Convert RGB -> BGR contiguous array expected by InsightFace/OpenCV.
    return np.ascontiguousarray(arr[:, :, ::-1])


def release_gpu_memory() -> None:
    """Force garbage collection and free PyTorch CUDA cache if loaded."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                if hasattr(torch_mod.cuda, "ipc_collect"):
                    torch_mod.cuda.ipc_collect()
        except Exception as exc:  # pragma: no cover - defensive cleanup
            logger.debug("Ignoring CUDA cleanup error: %s", exc)


class InsightFaceBackend:
    """Lazy-initialized InsightFace ``FaceAnalysis`` wrapper with clean VRAM unload."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        *,
        use_gpu: bool = True,
        det_size: tuple[int, int] = (640, 640),
        model_root: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.use_gpu = use_gpu
        self.det_size = det_size
        self.model_root = model_root
        self._app = None
        self.active_provider: str = "uninitialized"

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return

        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        available = ort.get_available_providers()
        if self.use_gpu and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ctx_id = 0
            self.active_provider = "CUDAExecutionProvider"
        else:
            providers = ["CPUExecutionProvider"]
            ctx_id = -1
            self.active_provider = "CPUExecutionProvider"

        kwargs: dict[str, object] = {"name": self.model_name, "providers": providers}
        if self.model_root is not None:
            kwargs["root"] = str(self.model_root)

        try:
            app = FaceAnalysis(**kwargs)
            app.prepare(ctx_id=ctx_id, det_size=self.det_size)
        except Exception as exc:
            if ctx_id == 0:
                logger.warning(
                    "CUDA initialization failed for InsightFace (%s); falling back to CPU.",
                    exc,
                )
                kwargs["providers"] = ["CPUExecutionProvider"]
                app = FaceAnalysis(**kwargs)
                app.prepare(ctx_id=-1, det_size=self.det_size)
                self.active_provider = "CPUExecutionProvider"
            else:
                raise

        self._app = app
        logger.info(
            "Loaded InsightFace model '%s' on %s",
            self.model_name,
            self.active_provider,
        )

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        self._ensure_loaded()
        assert self._app is not None
        raw_faces = self._app.get(image_bgr)
        detected: list[DetectedFace] = []
        for face in raw_faces:
            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                emb = getattr(face, "embedding", None)
            if emb is None:
                continue
            bbox = tuple(float(v) for v in face.bbox[:4])
            det_score = float(getattr(face, "det_score", 1.0))
            detected.append(
                DetectedFace(
                    bbox=bbox,
                    det_score=det_score,
                    embedding=l2_normalize(np.asarray(emb, dtype=np.float32)),
                )
            )
        return detected

    def close(self) -> None:
        if self._app is not None:
            # Drop ONNX Runtime model sessions explicitly before GC.
            models = getattr(self._app, "models", None)
            if isinstance(models, dict):
                models.clear()
            self._app = None
        self.active_provider = "unloaded"
        release_gpu_memory()


def _list_reference_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _fingerprint_refs(me_refs_dir: Path, people_refs_dir: Path | None) -> str:
    entries: list[str] = []
    for p in _list_reference_images(me_refs_dir):
        st = p.stat()
        entries.append(f"me:{p.name}:{st.st_size}:{int(st.st_mtime)}")

    if people_refs_dir is not None and people_refs_dir.is_dir():
        for person_dir in sorted(d for d in people_refs_dir.iterdir() if d.is_dir()):
            for p in _list_reference_images(person_dir):
                st = p.stat()
                entries.append(f"person:{person_dir.name}:{p.name}:{st.st_size}:{int(st.st_mtime)}")

    digest = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()
    return digest


class FaceEngine:
    """High-level Pass 1 orchestrator for enrollment, matching, and VRAM cleanup."""

    def __init__(
        self,
        config: OrganizerConfig | None = None,
        *,
        backend: FaceDetectorBackend | None = None,
        use_gpu: bool = True,
        min_face_px: int = MIN_FACE_PIXEL_SIDE,
        model_root: Path | None = None,
    ) -> None:
        self.config = config or load_config()
        self.min_face_px = min_face_px
        self._owns_backend = backend is None
        self.backend: FaceDetectorBackend = backend or InsightFaceBackend(
            model_name=self.config.defaults.face_model,
            use_gpu=use_gpu,
            model_root=model_root,
        )

    def __enter__(self) -> FaceEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self.backend.close()

    def _filter_faces(self, faces: list[DetectedFace]) -> list[DetectedFace]:
        min_score = self.config.defaults.min_face_det_score
        return [
            f
            for f in faces
            if f.det_score >= min_score and f.min_side >= self.min_face_px
        ]

    def enroll_directory(self, ref_dir: Path, name: str) -> FaceProfile | None:
        """Compute averaged L2-normalized embedding from reference photos in ``ref_dir``.

        If a reference photo has multiple faces, selects the largest face by
        bounding-box area and logs a warning so bystanders don't pollute the centroid.
        """
        image_paths = _list_reference_images(ref_dir)
        if not image_paths:
            return None

        embeddings: list[np.ndarray] = []
        skipped: list[str] = []

        for img_path in image_paths:
            try:
                bgr = load_image_bgr(img_path)
                faces = self._filter_faces(self.backend.detect(bgr))
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                logger.warning("Skipping unreadable reference image %s: %s", img_path, exc)
                skipped.append(img_path.name)
                continue

            if not faces:
                logger.warning("No qualifying face detected in reference image %s", img_path)
                skipped.append(img_path.name)
                continue

            if len(faces) > 1:
                logger.warning(
                    "Multiple faces (%d) in reference image %s; selecting largest face.",
                    len(faces),
                    img_path,
                )
            primary_face = max(faces, key=lambda f: f.area)
            embeddings.append(l2_normalize(primary_face.embedding))

        if not embeddings:
            return None

        centroid = l2_normalize(np.mean(np.stack(embeddings, axis=0), axis=0))
        return FaceProfile(
            name=name,
            embedding=centroid,
            sample_count=len(embeddings),
            skipped_files=tuple(skipped),
        )

    def enroll_all(
        self,
        me_refs_dir: str | Path,
        people_refs_dir: str | Path | None = None,
        *,
        cache_path: str | Path | None = None,
    ) -> EnrolledProfiles:
        """Enroll ``me_refs`` and optional ``people_refs/<person_name>/`` directories."""
        me_dir = Path(me_refs_dir)
        people_dir = Path(people_refs_dir) if people_refs_dir is not None else None
        fingerprint = _fingerprint_refs(me_dir, people_dir)

        cache_file = Path(cache_path) if cache_path is not None else None
        if cache_file is not None and cache_file.is_file():
            cached = self._load_cache(cache_file, fingerprint)
            if cached is not None:
                return cached

        me_profile = self.enroll_directory(me_dir, "me")
        people_profiles: dict[str, FaceProfile] = {}

        if people_dir is not None and people_dir.is_dir():
            for subdir in sorted(d for d in people_dir.iterdir() if d.is_dir()):
                person_name = subdir.name.strip()
                if not person_name:
                    continue
                profile = self.enroll_directory(subdir, person_name)
                if profile is not None:
                    people_profiles[person_name] = profile

        enrolled = EnrolledProfiles(me=me_profile, people=people_profiles)
        if cache_file is not None:
            self._save_cache(cache_file, fingerprint, enrolled)
        return enrolled

    @staticmethod
    def _save_cache(cache_file: Path, fingerprint: str, profiles: EnrolledProfiles) -> None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        meta: dict[str, object] = {"fingerprint": fingerprint, "me": None, "people": {}}

        if profiles.me is not None:
            arrays["me"] = profiles.me.embedding
            meta["me"] = {
                "sample_count": profiles.me.sample_count,
                "skipped_files": list(profiles.me.skipped_files),
            }

        people_meta: dict[str, dict[str, object]] = {}
        for name, prof in profiles.people.items():
            key = f"person__{name}"
            arrays[key] = prof.embedding
            people_meta[name] = {
                "key": key,
                "sample_count": prof.sample_count,
                "skipped_files": list(prof.skipped_files),
            }
        meta["people"] = people_meta
        arrays["__meta__"] = np.asarray(json.dumps(meta))
        np.savez(str(cache_file), **arrays)

    @staticmethod
    def _load_cache(cache_file: Path, expected_fingerprint: str) -> EnrolledProfiles | None:
        try:
            with np.load(str(cache_file), allow_pickle=False) as data:
                if "__meta__" not in data:
                    return None
                meta = json.loads(str(data["__meta__"].item()))
                if meta.get("fingerprint") != expected_fingerprint:
                    return None

                me_prof: FaceProfile | None = None
                if meta.get("me") is not None and "me" in data:
                    me_info = meta["me"]
                    me_prof = FaceProfile(
                        name="me",
                        embedding=l2_normalize(data["me"]),
                        sample_count=int(me_info["sample_count"]),
                        skipped_files=tuple(me_info.get("skipped_files", [])),
                    )

                people: dict[str, FaceProfile] = {}
                for name, pinfo in (meta.get("people") or {}).items():
                    key = str(pinfo["key"])
                    if key in data:
                        people[name] = FaceProfile(
                            name=name,
                            embedding=l2_normalize(data[key]),
                            sample_count=int(pinfo["sample_count"]),
                            skipped_files=tuple(pinfo.get("skipped_files", [])),
                        )
                return EnrolledProfiles(me=me_prof, people=people)
        except Exception as exc:
            logger.debug("Ignoring stale/corrupt face profile cache %s: %s", cache_file, exc)
            return None

    def analyze_image(
        self,
        file_path: Path,
        profiles: EnrolledProfiles,
        *,
        timestamp_source: str = "mtime",
    ) -> FaceAnalysisResult:
        """Detect faces in one image and match against enrolled ``me`` + named people."""
        bgr = load_image_bgr(file_path)
        faces = self._filter_faces(self.backend.detect(bgr))
        face_count = len(faces)

        if face_count == 0:
            return FaceAnalysisResult(
                face_count=0,
                has_me=False,
                me_similarity=None,
                people_tags=[],
                social_tag="no_people",
                pred_label=None,
                tags=[],
                confidence=None,
                reason="",
                needs_downstream=True,
            )

        me_threshold = self.config.defaults.me_similarity_threshold
        person_threshold = self.config.defaults.person_similarity_threshold

        best_me_sim: float | None = None
        has_me = False
        matched_people: set[str] = set()

        for face in faces:
            face_matched_me = False
            if profiles.me is not None:
                sim = cosine_similarity(face.embedding, profiles.me.embedding)
                if best_me_sim is None or sim > best_me_sim:
                    best_me_sim = sim
                if sim >= me_threshold:
                    has_me = True
                    face_matched_me = True

            if not face_matched_me and profiles.people:
                best_person_name: str | None = None
                best_person_sim = -1.0
                for person_name, prof in profiles.people.items():
                    sim = cosine_similarity(face.embedding, prof.embedding)
                    if sim > best_person_sim:
                        best_person_sim = sim
                        best_person_name = person_name
                if best_person_name is not None and best_person_sim >= person_threshold:
                    matched_people.add(best_person_name)

        people_tags = sorted(matched_people)
        rounded_me_sim = round(best_me_sim, 4) if best_me_sim is not None else None

        if has_me:
            assert best_me_sim is not None
            social_tag = "solo_me" if face_count == 1 else "group_with_me"
            # Confidence scales smoothly from 0.72 at threshold up to 0.98 for strong matches.
            margin = max(0.0, best_me_sim - me_threshold)
            confidence = round(min(0.98, 0.72 + margin * 1.4), 3)
            tags = ["me"]
            if face_count > 1:
                tags.append("others")
            primary = self.config.resolve_primary(tags)
            reason = (
                f"Matched enrolled 'me' face (cosine={rounded_me_sim:.3f}, "
                f"faces={face_count}, social={social_tag})."
            )
            return FaceAnalysisResult(
                face_count=face_count,
                has_me=True,
                me_similarity=rounded_me_sim,
                people_tags=people_tags,
                social_tag=social_tag,
                pred_label=primary,
                tags=tags,
                confidence=confidence,
                reason=reason,
                needs_downstream=False,
            )

        # Faces present, none matched 'me'.
        social_tag = "others_only"
        if people_tags or timestamp_source == "exif":
            confidence = 0.90 if people_tags else 0.84
            detail = (
                f"matched people={people_tags}"
                if people_tags
                else "camera EXIF present"
            )
            reason = f"Detected {face_count} non-me face(s) ({detail})."
            return FaceAnalysisResult(
                face_count=face_count,
                has_me=False,
                me_similarity=rounded_me_sim,
                people_tags=people_tags,
                social_tag=social_tag,
                pred_label="others",
                tags=["others"],
                confidence=confidence,
                reason=reason,
                needs_downstream=False,
            )

        # EXIF-stripped image with unknown faces (could be friends on WhatsApp,
        # OR anime characters, memes, or movie posters). Leave pred_label unset
        # so it stays pending for Pass 2/3 VLM without polluting the Review Queue
        # with a false 'others' label!
        return FaceAnalysisResult(
            face_count=face_count,
            has_me=False,
            me_similarity=rounded_me_sim,
            people_tags=people_tags,
            social_tag=social_tag,
            pred_label=None,
            tags=[],
            confidence=None,
            reason=(
                f"Detected {face_count} unknown face(s) in EXIF-stripped image; "
                "deferring to OCR/VLM to distinguish real photo from anime/meme/screenshot."
            ),
            needs_downstream=True,
        )


ProgressCallback = Callable[[int, int, str], None]


def run_pass1(
    db: Database,
    config: OrganizerConfig | None = None,
    *,
    me_refs_dir: str | Path = "data/me_refs",
    people_refs_dir: str | Path = "data/people_refs",
    cache_path: str | Path | None = "data/face_profiles.npz",
    use_gpu: bool = True,
    force: bool = False,
    backend: FaceDetectorBackend | None = None,
    progress_cb: ProgressCallback | None = None,
) -> Pass1Summary:
    """Execute Pass 1 across all eligible DB rows and unload face models on exit."""
    cfg = config or load_config()
    summary = Pass1Summary()

    rows = [r for r in db.list_images() if r.get("status") != "error"]
    targets = [r for r in rows if force or r.get("face_count") is None]
    summary.skipped = len(rows) - len(targets)

    if not targets:
        return summary

    with FaceEngine(cfg, backend=backend, use_gpu=use_gpu) as engine:
        profiles = engine.enroll_all(
            me_refs_dir,
            people_refs_dir,
            cache_path=cache_path,
        )
        summary.enrolled_me_samples = profiles.me.sample_count if profiles.me else 0
        summary.enrolled_people_count = len(profiles.people)

        total = len(targets)
        for idx, row in enumerate(targets, start=1):
            file_path = Path(str(row["file_path"]))
            if progress_cb is not None:
                progress_cb(idx, total, str(file_path))

            if not file_path.is_file():
                logger.warning("Missing image during Pass 1: %s", file_path)
                db.update_image(
                    int(row["id"]),
                    status="error",
                    error_message=f"FileNotFoundError: {file_path}",
                )
                summary.errors += 1
                continue

            try:
                result = engine.analyze_image(
                    file_path,
                    profiles,
                    timestamp_source=str(row.get("timestamp_source") or "mtime"),
                )
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                logger.warning("Pass 1 failed on %s: %s", file_path, exc)
                db.update_image(
                    int(row["id"]),
                    status="error",
                    error_message=f"{type(exc).__name__}: {exc}",
                )
                summary.errors += 1
                continue

            update_fields: dict[str, object] = {
                "face_count": result.face_count,
                "has_me": 1 if result.has_me else 0,
                "me_similarity": result.me_similarity,
                "people_tags_json": dumps_json_list(result.people_tags),
                "social_tag": result.social_tag,
            }

            # Preserve any existing manual_label and already-exported status.
            has_manual = row.get("manual_label") is not None
            if result.pred_label is not None:
                update_fields["pred_label"] = result.pred_label
                update_fields["tags_json"] = dumps_json_list(result.tags)
                update_fields["confidence"] = result.confidence
                update_fields["reason"] = result.reason
                update_fields["model_version"] = f"insightface:{cfg.defaults.face_model}"

                if not has_manual and row.get("status") != "exported":
                    if not result.needs_downstream:
                        thresh = cfg.threshold_for(result.pred_label)
                        conf = float(result.confidence or 0.0)
                        update_fields["status"] = "auto" if conf >= thresh else "review"
                    else:
                        update_fields["status"] = "pending"

            db.update_image(int(row["id"]), **update_fields)
            summary.processed += 1

            if result.face_count == 0:
                summary.no_faces += 1
            elif result.has_me:
                summary.me_matches += 1
            else:
                summary.others_matches += 1

    return summary


@dataclass(frozen=True)
class CalibrationEntry:
    file_name: str
    file_path: str
    face_count: int
    me_similarity: float | None
    people_tags: list[str]
    predicted_me: bool


def calibrate_folder(
    sample_folder: str | Path,
    config: OrganizerConfig | None = None,
    *,
    me_refs_dir: str | Path = "data/me_refs",
    people_refs_dir: str | Path = "data/people_refs",
    use_gpu: bool = True,
    backend: FaceDetectorBackend | None = None,
) -> list[CalibrationEntry]:
    """Score all images in ``sample_folder`` against ``me_refs`` for threshold tuning."""
    cfg = config or load_config()
    folder = Path(sample_folder)
    files = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    entries: list[CalibrationEntry] = []

    with FaceEngine(cfg, backend=backend, use_gpu=use_gpu) as engine:
        profiles = engine.enroll_all(me_refs_dir, people_refs_dir, cache_path=None)
        for img_path in files:
            try:
                res = engine.analyze_image(img_path, profiles)
            except Exception as exc:
                logger.warning("Calibration skipped %s: %s", img_path, exc)
                continue
            entries.append(
                CalibrationEntry(
                    file_name=img_path.name,
                    file_path=str(img_path),
                    face_count=res.face_count,
                    me_similarity=res.me_similarity,
                    people_tags=res.people_tags,
                    predicted_me=res.has_me,
                )
            )

    entries.sort(
        key=lambda e: (e.me_similarity is not None, e.me_similarity or -2.0),
        reverse=True,
    )
    return entries


def format_calibration_report(
    entries: list[CalibrationEntry],
    threshold: float,
) -> str:
    """Format a readable CLI calibration table + threshold sweep summary."""
    lines = [
        f"Face Calibration Report (active me_similarity_threshold={threshold:.2f})",
        "-" * 74,
        f"{'Sim':>7}  {'Faces':>5}  {'Match':>5}  {'People':<18}  File",
        "-" * 74,
    ]
    for e in entries:
        sim_str = f"{e.me_similarity:.4f}" if e.me_similarity is not None else "  N/A "
        match_str = "ME" if e.predicted_me else "-"
        people_str = ",".join(e.people_tags) if e.people_tags else "-"
        lines.append(
            f"{sim_str:>7}  {e.face_count:>5}  {match_str:>5}  {people_str:<18}  {e.file_name}"
        )

    scored = [e.me_similarity for e in entries if e.me_similarity is not None]
    if scored:
        lines.append("-" * 74)
        sweep = []
        for cand in (0.30, 0.35, 0.40, 0.42, 0.45, 0.50, 0.55):
            cnt = sum(1 for s in scored if s >= cand)
            sweep.append(f">={cand:.2f}: {cnt}/{len(scored)}")
        lines.append("Threshold sweep: " + " | ".join(sweep))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LensLoom Pass 1: Offline face enrollment, matching & calibration."
    )
    parser.add_argument("--db", default="data/organizer.db", help="Path to SQLite database.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to categories.yaml.")
    parser.add_argument("--me-refs", default="data/me_refs", help="Folder with 5-10 selfies of you.")
    parser.add_argument(
        "--people-refs",
        default="data/people_refs",
        help="Optional folder with subfolders <person_name>/ of reference photos.",
    )
    parser.add_argument(
        "--calibrate",
        default=None,
        help="Run threshold calibration report on a sample folder without touching the DB.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPUExecutionProvider.")
    parser.add_argument("--force", action="store_true", help="Re-run face detection on all rows.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)

    if args.calibrate:
        entries = calibrate_folder(
            args.calibrate,
            cfg,
            me_refs_dir=args.me_refs,
            people_refs_dir=args.people_refs,
            use_gpu=not args.cpu,
        )
        print(format_calibration_report(entries, cfg.defaults.me_similarity_threshold))
        return 0

    db = Database(args.db)
    summary = run_pass1(
        db,
        cfg,
        me_refs_dir=args.me_refs,
        people_refs_dir=args.people_refs,
        use_gpu=not args.cpu,
        force=args.force,
    )
    print(
        f"Pass 1 complete: processed={summary.processed}, skipped={summary.skipped}, "
        f"me={summary.me_matches}, others={summary.others_matches}, "
        f"no_faces={summary.no_faces}, errors={summary.errors}, "
        f"enrolled_me={summary.enrolled_me_samples}, enrolled_people={summary.enrolled_people_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

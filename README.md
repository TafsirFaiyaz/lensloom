# LensLoom

**LensLoom** is a **100% local, privacy-first** desktop / local-web image organizer engineered for consumer NVIDIA GPUs (built and verified on an Intel Core i5-12400F, 16 GB RAM, NVIDIA RTX 3060 Ti 8 GB VRAM). Zero cloud uploads, zero external API keys, read-only source folders by default, and full reversible export undo.

---

## Architecture & Core Guarantees

- **100% Offline Inference & Loopback Privacy Guard:**
  - **Pass 0 (CPU):** EXIF timestamp/GPS parsing, `pillow-heif` HEIC/HEIF decoding, streaming `sha256`, 64-bit `pHash` burst clustering, resolution-normalized Laplacian blur scoring, offline `reverse_geocoder` (`mode=1`), 30-minute location inheritance for EXIF-stripped (WhatsApp/Messenger) photos, and Auto-Trip/Event clustering (`2026-12 · Cox's Bazar`).
  - **Pass 1 (Face Engine → Unload):** `InsightFace` (`buffalo_l`) on `CUDAExecutionProvider` (or CPU fallback). Enrolls 5–10 selfies in `data/me_refs/` and optional named people in `data/people_refs/<name>/`, assigns `me` / `others` + `solo_me` / `group_with_me` / `others_only` / `no_people`, caches centroids in `data/face_profiles.npz`, and unloads ONNX sessions before Pass 2.
  - **Pass 2 (OCR & Rules → Unload):** `EasyOCR` (`en`, `ar`) + fast deterministic rules (diacritic-normalized Arabic/English Quran & Hadith markers, AI prompts, code/terminal tracebacks, invoices/receipts, lecture notes), freeing PyTorch VRAM before Pass 3.
  - **Pass 3 (Local VLM → Unload):** Loopback-only Ollama HTTP client (`http://127.0.0.1:11434`, `qwen2.5vl:3b`) classifying ambiguous memes/quotes/calligraphy/screenshots with strict JSON validation + lightweight `scene_tags` tagging on real photos, followed by explicit `keep_alive: 0` VRAM eviction.
- **8 GB VRAM-Safe & Resumable:** Only one ML model is ever loaded in VRAM at a time. Every image is checkpointed immediately to SQLite WAL (`data/organizer.db`) with an auto-synced **SQLite FTS5** search index.
- **Config-Driven Taxonomy:** Edit [`categories.yaml`](categories.yaml) to add/rename categories, change priority rules, tune confidence/similarity thresholds, or customize export folder templates without touching Python code.
- **Read-Only Source & Safe Undo:** Scanning never modifies source folders. Organizing defaults to virtual albums (dry-run); exports write to a separate destination via `hardlink`, `symlink`, `copy`, or `move`, logging both SQLite and JSON manifests (`manifests/`) for one-click **Undo Last Export**.

---

## Setup (Windows 11 / Linux)

### 1. Prerequisites
- **Python 3.11 or 3.12** (recommended via [`uv`](https://docs.astral.sh/uv/))
- **NVIDIA GPU (8 GB+ VRAM)** with CUDA 12.x driver (CPU mode also supported via `--cpu`)
- **[Ollama](https://ollama.com/)** installed locally for Pass 3:
  ```powershell
  ollama pull qwen2.5vl:3b
  ```

### 2. Install Dependencies
```powershell
# Create an isolated Python 3.11 virtual environment
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

# Install CUDA 12.4 PyTorch (RTX 3060 Ti / CUDA 12.x)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies
uv pip install -r requirements.txt

# IMPORTANT: InsightFace pulls CPU onnxruntime; restore onnxruntime-gpu so CUDAExecutionProvider stays active
uv pip uninstall onnxruntime
uv pip install --reinstall-package onnxruntime-gpu onnxruntime-gpu
```

### 3. Enroll Your Reference Faces (Optional, Gitignored)
```text
data/
├── me_refs/              # Put 5–10 clear selfies of yourself here
└── people_refs/          # Optional named people folders
    ├── Mom/
    └── BestFriend/
```

---

## Running LensLoom

### Native Desktop App (Recommended — Zero Browser Chrome)
Double-click **`LensLoom.bat`** (or run `python desktop.py`) to launch **LensLoom** as a standalone native desktop window powered by Windows Edge WebView2 (or GTK/Qt on Linux) with an embedded loopback backend, native OS folder pickers, "Reveal in File Explorer", and automatic clean shutdown when closed:

```powershell
# Launch the native desktop application
.\LensLoom.bat
# Or from terminal:
python desktop.py

# Optional: install a Windows Start Menu or Desktop shortcut with the LensLoom icon
python scripts\create_shortcut.py --start-menu
python scripts\create_shortcut.py --desktop
```

### Browser / Server Mode (Optional)
```powershell
python app.py
# Then open http://127.0.0.1:8000
```

Inside the app you get:
- **Scan Folder** drawer (native OS folder picker + pass selection + live SSE progress bar)
- **Gallery** with multi-filter sidebar (Category, Country/City, Year-Month, Auto-Trips/Events, Social/Named People, Scene Tags, Blurry/Bursts/Duplicates), instant **FTS5 full-text search**, and **Reveal in File Explorer**
- **Review Queue** tab for low-confidence items (`< 0.70`) with **`1–9` / `0` keyboard shortcuts**
- **Face Calibration** tab with one-click **Open `me_refs` Folder**, live `me_similarity` slider & instant threshold re-apply
- **Export & Undo** modal with native folder picker, dry-run template preview, mode selector (`Hardlink`/`Symlink`/`Copy`/`Move`), **Open Export Folder**, and one-click **Undo Last Export**

### CLI Usage
```powershell
# Run full sequential pipeline (Pass 0 -> 1 -> 2 -> 3)
python -m organizer.pipeline "D:\Photos\CameraRoll"

# Run CPU-only or skip VLM if Ollama is not running yet
python -m organizer.pipeline "D:\Photos\CameraRoll" --skip-vlm

# Calibrate face similarity threshold on a sample folder (read-only)
python -m organizer.faces --calibrate "D:\Photos\SampleMix"

# Dry-run export preview & execute / undo
python -m organizer.exporter --dest sorted --mode hardlink --dry-run
python -m organizer.exporter --dest sorted --mode hardlink
python -m organizer.exporter --undo
```

---

## Testing & Privacy Safety

```powershell
pytest -v
```

`.gitignore` strictly excludes `data/`, `sorted/`, `exports/`, `manifests/`, `*.db*`, `.venv/`, local model caches, and raw image extensions (`*.jpg`, `*.png`, `*.webp`, `*.heic`, etc.). Tests synthesize tiny images inside pytest's temporary directories so no personal photos ever enter Git.

---

## Milestones

- [x] **Milestone 1:** Repo bootstrap, strict `.gitignore`, `categories.yaml`, config validator & tests
- [x] **Milestone 2:** SQLite + FTS5 schema & Pass 0 ingestion (EXIF, offline geo, event clustering, pHash bursts, blur)
- [x] **Milestone 3:** Pass 1 offline face enrollment & matching (`InsightFace`)
- [x] **Milestone 4:** Pass 2 & 3 pipeline (`EasyOCR`, fast rules, `Ollama qwen2.5vl:3b`, VRAM-safe orchestrator)
- [x] **Milestone 5:** Safe templated exporter & manifest-backed undo
- [x] **Milestone 6:** FastAPI backend & vanilla HTML/CSS/JS local web dashboard

# LensLoom

**LensLoom** is a **100% local, privacy-first** desktop / local-web image organizer built for consumer NVIDIA GPUs (tested on RTX 3060 Ti, 8 GB VRAM). Zero cloud uploads, zero external API keys, read-only source folders by default, and full export undo support.

## Core Design Principles

- **100% Offline Inference:** Face recognition (`InsightFace`), multilingual OCR (`EasyOCR` for English + Arabic), vision-language classification (`Ollama` + `qwen2.5vl:3b`), and GPS reverse geocoding (`reverse_geocoder`) all run locally.
- **8 GB VRAM-Safe Sequential Pipeline:** Models are never loaded concurrently. Each pass runs to completion with SQLite checkpointing and explicitly frees GPU memory before the next pass starts.
- **Read-Only Source Guarantee:** Scanning only reads files. Organizing defaults to virtual albums (dry-run); exports write to a separate destination using Hardlink / Symlink / Copy / Move with a reversible manifest log.
- **Config-Driven Taxonomy:** All categories, priority rules, confidence thresholds, and export path templates live in [`categories.yaml`](categories.yaml).

## Hardware & Prerequisites

- **Python:** 3.11 or 3.12 (recommended: `uv venv .venv --python 3.11`)
- **GPU (Recommended):** NVIDIA GPU with 8 GB+ VRAM & CUDA 12.x drivers
- **Ollama:** Required for Pass 3 (`ollama pull qwen2.5vl:3b`)

## Quick Start (Milestone 1)

```powershell
# 1. Create a Python 3.11 virtual environment (uses uv)
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

# 2. Install CUDA-enabled PyTorch (for RTX 3060 Ti / CUDA 12.4)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install project dependencies (re-apply onnxruntime-gpu after insightface so CUDAExecutionProvider stays active)
uv pip install -r requirements.txt
uv pip uninstall onnxruntime
uv pip install --reinstall-package onnxruntime-gpu onnxruntime-gpu

# 4. Run validation tests
pytest
```

## Privacy & Git Safety

`.gitignore` strictly excludes:
- `data/` (enrollment selfies in `data/me_refs/`, `data/people_refs/`, local SQLite DBs)
- `sorted/`, `exports/`, `manifests/`
- `*.db`, `*.sqlite*`, `.venv/`, and raw image files (`*.jpg`, `*.png`, `*.webp`, `*.heic`, etc.)

## Roadmap

- [x] **Milestone 1:** Repo bootstrap, strict `.gitignore`, `categories.yaml`, config validator & tests
- [x] **Milestone 2:** SQLite + FTS5 schema & Pass 0 ingestion (EXIF, offline geo, event clustering, pHash bursts, blur)
- [x] **Milestone 3:** Pass 1 offline face enrollment & matching (`InsightFace`)
- [x] **Milestone 4:** Pass 2 & 3 pipeline (`EasyOCR`, fast rules, `Ollama qwen2.5vl:3b`, VRAM-safe orchestrator)
- [x] **Milestone 5:** Safe templated exporter & manifest-backed undo
- [ ] **Milestone 6:** FastAPI backend & vanilla HTML/CSS/JS local web dashboard

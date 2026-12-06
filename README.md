# BuvisDataExtractor

IFC element-level feature extractor + manual classification tool, for building
a balanced, class-diverse training dataset from uploaded IFC models.

## Architecture

- `backend/` - FastAPI + ifcopenshell. Parses uploaded IFC files and runs a
  one-time background warm pass per model (ifcopenshell's multi-threaded C++
  iterator for geometry, then 8 feature categories per element - geometry,
  quantities, properties/material, hierarchy, relationships, location,
  category, fine geometry). Every element's result is persisted to
  `backend/data/feature_cache/` (SQLite row + NPZ), independent of the
  source IFC file - so once a model has been warmed once, browsing/
  classifying its elements never needs the `.ifc` file open again. At most
  one model's parsed IFC file is held in memory at a time (dropped
  immediately once its warm pass finishes); SQLite runs in WAL mode so reads
  and writes don't block each other. Enforces per-class target counts +
  model-diversity gating, and exports the labeled dataset as Parquet
  (tabular) + NPZ (geometry arrays per element).
- `frontend/` - Vite + React + TypeScript. Upload/summary UI, a full-model
  viewer (That Open Components / web-ifc, offline - wasm and worker are
  bundled locally, no CDN calls), a custom Three.js viewer for the raw
  per-element mesh extracted by ifcopenshell, the classify-loop UI (scoped to
  all elements or a single IFC class, with Prev/Next review navigation), and
  a review page listing every classified element with a thumbnail + delete.

## Prerequisites

- Python 3.12
- Node.js 20+ and npm
- Windows (the commands below use PowerShell; macOS/Linux equivalents are
  noted where they differ)

## Setup (first time, on a fresh clone)

### Backend

```
cd backend
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### Frontend

```
cd frontend
npm install
```

## Running it

Backend (default `http://127.0.0.1:8001` - see `frontend/src/api.ts` `BASE`
if you change the port):

```
cd backend
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
python -m uvicorn app.main:app --reload --port 8001
```

(Use `python -m uvicorn`, not the bare `uvicorn` command - on Windows with
Smart App Control enabled, the `uvicorn.exe` launcher stub in `venv\Scripts`
is a locally pip-generated, unsigned executable with no reputation, and gets
blocked outright. Running it via `python -m` goes through the signed
`python.exe` interpreter instead, which isn't affected.)

**`--reload` is unreliable in some environments.** If you find the
file-watcher logs `Reloading...` but the server keeps serving pre-edit code,
restart manually instead of relying on `--reload`:

```
cd backend
.\restart.ps1
```

(kills whatever's listening on :8001, including orphaned reload workers,
and relaunches without `--reload`). Or do it by hand: find the PID with
`Get-NetTCPConnection -LocalPort 8001`, `Stop-Process -Id <pid> -Force`,
then rerun the `python -m uvicorn` command above. On macOS/Linux, find the
PID with `lsof -i :8001` and `kill <pid>`.

Frontend (prints its own port):

```
cd frontend
npm run dev
```

Open the printed frontend URL in a browser. The two services talk over
plain HTTP/CORS; nothing needs to be built for dev.

## Guide

Everything below is also available in-app via the **?** button in the
header.

### Model viewer selection

- Click an element to select it.
- Ctrl/Cmd-click adds an element to a multi-selection.
- Shift-click a selected element to remove it from the selection.
- Right-click-drag to box-select - drag right for window select, drag left
  for crossing select.
- Right-click a selection for Hide / Isolate / Merge.

### Bulk classifying

Drag a classification chip from the scope bar, or your current viewer
selection, onto a class button to classify every one of its elements at
once.

### Classes

A newly added class is available for manual labeling right away, but
existing trained models won't predict it until they're retrained.

### Uploads

Up to 10 IFC files can be uploaded at once.

## Workflow

1. Set "Class target" (applies the same number to every class) before
   classifying, so balancing is active from the start.
2. Upload an IFC file. You'll see its name, element count, and the unique
   IFC classes present.
3. In the Classify tab, optionally scope traversal to a single IFC class
   using the chip bar (e.g. "IfcRailing 0/6") or stay on "All". Step through
   with Prev/Next (works over already-labeled elements too, for review) or
   "Jump to next unlabeled". Each element shows all 8 feature categories,
   the full-model viewer with that element highlighted, and an isolated
   mesh viewer of its extracted geometry.
4. Click a target class to classify it. A class button disables once its
   target is reached, or once the *current model* has already contributed
   its per-model cap toward that class - this forces contributions from
   multiple distinct source models before any class can fill up (toggle via
   "Diversity" in the header).
5. Switch to the "Review classified" tab to see every classified element so
   far as a table (one row per element, with a lazily-rendered mesh
   thumbnail and every feature as a column). Use "View" to inspect a bigger
   interactive mesh, or "Del" to undo a misclassification - this clears its
   label, frees its slot in the class budget, and removes its stored
   geometry, so it becomes available to reclassify.
6. Upload more models and repeat until every class you care about is full.
7. "Export" consolidates every classified element into
   `backend/data/dataset/buvisdata_dataset.parquet`, with each row's
   `geometry_npz_path` pointing at its NPZ file under `backend/data/geometry/`.
   "Reconcile" recomputes class counts directly from the labeled elements,
   in case a budget number ever drifts.

Classes themselves are configurable at runtime (add/delete in the sidebar) -
the list in `backend/app/config.py` is only the seed default for a fresh
database.

Elements are keyed by `source_filename + GlobalId`. Missing Psets/Qtos/
materials/representations never abort extraction - the corresponding fields
just come back `null`. Classification progress (budgets, labels, and the
frontend's active model/scope/cursor position) persists across restarts.

## Notes

- `backend/scripts/make_sample_ifc.py` generates a tiny synthetic IFC for
  quick local testing without needing a real project file.
- The review page's mesh thumbnails use one shared, reused WebGL renderer
  (not one context per row) and only fetch/render once a row scrolls into
  view, so it stays responsive at hundreds of rows.
- Model retraining is run and monitored outside of this app (not triggered
  or displayed in the UI).

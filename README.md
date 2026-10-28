# buvisdata

IFC element-level feature extractor + manual classification tool, for building
a balanced training dataset (Door/Window/Wall/Slab/Beam/Column/Pile/Pile
cap/Pier/Girder/Others) from uploaded IFC models.

## Architecture

- `backend/` - FastAPI + ifcopenshell. Parses uploaded IFC files, pre-warms
  every element's geometry with ifcopenshell's multi-threaded C++ iterator
  (fast even on thousands of elements), extracts the 8 feature categories per
  element (geometry, quantities, properties/material, hierarchy,
  relationships, location, category, fine geometry), enforces per-class
  target counts + model-diversity gating, and exports the labeled dataset as
  Parquet (tabular) + NPZ (geometry arrays per element).
- `frontend/` - Vite + React + TypeScript. Upload/summary UI, a full-model
  viewer (That Open Components / web-ifc, offline - wasm and worker are
  bundled locally, no CDN calls), a custom Three.js viewer for the raw
  per-element mesh extracted by ifcopenshell, the classify-loop UI (scoped to
  all elements or a single IFC class, with Prev/Next review navigation), and
  a review page listing every classified element with a thumbnail + delete.

## Running it

Backend (default http://127.0.0.1:8001 - see `frontend/src/api.ts` `BASE` if
you change the port):

```
cd backend
venv\Scripts\activate
uvicorn app.main:app --reload --port 8001
```

Frontend (prints its own port):

```
cd frontend
npm run dev
```

Open the printed frontend URL in a browser. The two services talk over
plain HTTP/CORS; nothing needs to be built for dev.

## Workflow

1. Set "Target per class" (applies the same number to every class) before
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
   its per-model cap (`ceil(target / 5)`) toward that class - this forces at
   least 5 distinct source models to contribute before any class can fill up.
5. Switch to the "Review classified" tab to see every classified element so
   far as a table (one row per element, with a lazily-rendered mesh
   thumbnail and every feature as a column). Use "View" to inspect a bigger
   interactive mesh, or "Delete" to undo a misclassification - this clears
   its label, frees its slot in the class budget, and removes its stored
   geometry, so it becomes available to reclassify.
6. Upload more models and repeat until every class you care about is full.
7. "Export dataset" consolidates every classified element into
   `backend/data/dataset/buvisdata_dataset.parquet`, with each row's
   `geometry_npz_path` pointing at its NPZ file under `backend/data/geometry/`.

Elements are keyed by `source_filename + GlobalId`. Missing Psets/Qtos/
materials/representations never abort extraction - the corresponding fields
just come back `null`. Classification progress (budgets, labels, and now the
frontend's active model/scope/cursor position) persists across restarts.

## Notes

- `backend/scripts/make_sample_ifc.py` generates a tiny synthetic IFC for
  quick local testing without needing a real project file (not committed).
- The review page's mesh thumbnails use one shared, reused WebGL renderer
  (not one context per row) and only fetch/render once a row scrolls into
  view, so it stays responsive at hundreds of rows.

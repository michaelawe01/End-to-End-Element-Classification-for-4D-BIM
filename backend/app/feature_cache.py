"""Persistent per-element extraction cache: every element's tabular features
+ geometry arrays, independent of label status. This is what lets classify/
browse requests be served without the source IFC file open - see
app/session.py (populates it during the warm pass) and app/api/elements.py,
app/api/dataset.py (read it before falling back to a live session)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from app import db, storage
from app.config import FEATURE_CACHE_DIR


def _npz_path_for(model_filename: str, global_id: str) -> Path:
    # Hashed, not the raw GlobalId - see storage.npz_filename_for's
    # docstring: GlobalIds are case-sensitive but Windows filesystems
    # aren't, so two elements differing only in case would otherwise
    # silently overwrite each other's cached geometry on disk.
    model_dir = FEATURE_CACHE_DIR / Path(model_filename).stem
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / storage.npz_filename_for(global_id)


def get(model_id: int, global_id: str) -> dict[str, Any] | None:
    row = db.get_feature_cache_row(model_id, global_id)
    if row is None:
        return None
    npz_path = Path(row["mesh_npz_path"])
    try:
        with np.load(npz_path) as data:
            geometry_arrays = {k: data[k] for k in data.files}
    except FileNotFoundError:
        return None
    return {"tabular": json.loads(row["tabular_json"]), "geometry_arrays": geometry_arrays}


def put(model_id: int, global_id: str, model_filename: str, tabular: dict[str, Any], geometry_arrays: dict[str, Any]) -> None:
    npz_path = _npz_path_for(model_filename, global_id)
    np.savez_compressed(npz_path, **geometry_arrays)
    db.put_feature_cache_row(model_id, global_id, json.dumps(tabular, default=str), str(npz_path))


def is_complete(model_id: int, total_elements: int) -> bool:
    return total_elements > 0 and db.count_feature_cache(model_id) >= total_elements


def drop_model_cache(model_filename: str) -> None:
    """Removes a deleted model's cached NPZ files. The SQL rows are dropped
    separately by db.delete_model_rows (same transaction as the rest of the
    model's bookkeeping)."""
    model_dir = FEATURE_CACHE_DIR / Path(model_filename).stem
    shutil.rmtree(model_dir, ignore_errors=True)

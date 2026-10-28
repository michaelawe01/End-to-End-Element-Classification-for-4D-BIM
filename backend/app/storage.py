"""Persists classified elements as NPZ (geometry arrays) + an append-only
JSONL manifest of tabular features, consolidated into a single Parquet file
on export. Keyed by GlobalId + source filename."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import DATASET_PARQUET, GEOMETRY_DIR, LABELS_JSONL
from app.db import now_iso


def write_versioned_parquet(df: pd.DataFrame, base_path: Path) -> Path:
    """Writes df to a timestamped sibling of base_path (e.g.
    tabular_20261025T213045Z.parquet), then refreshes base_path itself as a
    convenience "latest" copy. The timestamped file is never overwritten, so
    a later export can never silently destroy an earlier one - base_path is
    the only thing that changes, and it's always a copy, not the original."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    versioned_path = base_path.with_name(f"{base_path.stem}_{timestamp}{base_path.suffix}")
    df.to_parquet(versioned_path, index=False)
    df.to_parquet(base_path, index=False)
    return versioned_path


def element_key(source_filename: str, global_id: str) -> str:
    return f"{source_filename}__{global_id}"


def npz_path_for(source_filename: str, global_id: str) -> Path:
    model_dir = GEOMETRY_DIR / Path(source_filename).stem
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / f"{global_id}.npz"


def write_geometry_npz(source_filename: str, global_id: str, arrays: dict[str, Any]) -> Path:
    path = npz_path_for(source_filename, global_id)
    np.savez_compressed(path, **arrays)
    return path


def append_label_record(
    model_id: int,
    source_filename: str,
    global_id: str,
    label: str,
    tabular_features: dict[str, Any],
    npz_path: Path,
) -> None:
    record = {
        "key": element_key(source_filename, global_id),
        "model_id": model_id,
        "source_filename": source_filename,
        "global_id": global_id,
        "label": label,
        "classified_at": now_iso(),
        "geometry_npz_path": str(npz_path.relative_to(GEOMETRY_DIR.parent)),
        **tabular_features,
    }
    LABELS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _read_all_lines() -> list[dict[str, Any]]:
    if not LABELS_JSONL.exists():
        return []
    rows = []
    with open(LABELS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def list_labels() -> list[dict[str, Any]]:
    """Latest record per key (re-labeling overwrites the previous entry)."""
    by_key: dict[str, dict[str, Any]] = {}
    for r in _read_all_lines():
        by_key[r["key"]] = r
    return sorted(by_key.values(), key=lambda r: r.get("classified_at") or "", reverse=True)


def get_label(key: str) -> dict[str, Any] | None:
    for r in list_labels():
        if r["key"] == key:
            return r
    return None


def delete_label(key: str) -> dict[str, Any] | None:
    """Removes every JSONL line for this key and its NPZ file. Returns the
    deleted record (as it last stood) so the caller can undo budget/db
    bookkeeping, or None if the key didn't exist."""
    rows = _read_all_lines()
    record = None
    remaining = []
    for r in rows:
        if r["key"] == key:
            record = r
        else:
            remaining.append(r)
    if record is None:
        return None

    with open(LABELS_JSONL, "w", encoding="utf-8") as f:
        for r in remaining:
            f.write(json.dumps(r) + "\n")

    npz_rel = record.get("geometry_npz_path")
    if npz_rel:
        npz_abs = GEOMETRY_DIR.parent / npz_rel
        npz_abs.unlink(missing_ok=True)

    return record


def load_mesh_arrays(npz_relpath: str) -> dict[str, Any]:
    npz_abs = GEOMETRY_DIR.parent / npz_relpath
    with np.load(npz_abs) as data:
        return {k: data[k].tolist() for k in data.files}


def export_dataset_parquet() -> dict[str, Any]:
    rows = list_labels()
    if not rows:
        return {"rows": 0, "path": None}
    df = pd.DataFrame(rows)
    versioned_path = write_versioned_parquet(df, DATASET_PARQUET)
    return {"rows": len(df), "path": str(versioned_path), "latest_path": str(DATASET_PARQUET)}

"""One-off backfill: adds 3 new tabular features (fine_normal_vertical_frac,
fine_normal_horizontal_frac, fine_normal_planarity) to every existing label
record, computed from each element's already-cached fine_face_normals/
fine_face_areas arrays (extracted and stored per element since
app/extraction/fine_geometry.py was added, but never previously read by
anything - see training/data.py's module docstring). No IFC re-opening
needed - these arrays already live in every element's .npz.

Appends a corrected record per key via storage.append_label_record(), the
same idiom scripts/repair_corrupted_labels.py uses - list_labels() keeps
only the latest record per key, so this never destructively rewrites
labels.jsonl in place.

Run standalone (backend NOT serving classify traffic at the same time, to
avoid interleaving with a live append):
    venv\\Scripts\\python.exe scripts\\backfill_fine_geometry_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app import storage  # noqa: E402

NEW_FEATURE_NAMES = ["fine_normal_vertical_frac", "fine_normal_horizontal_frac", "fine_normal_planarity"]
# |normal_z| above this threshold (cos(45deg)) counts as a vertically-facing
# surface (e.g. a slab's top/bottom); below it counts as horizontally-facing
# (e.g. a wall's side faces) - a simple 45-degree split, not trying to
# reproduce geom_orientation's own (different) elongation-axis logic.
VERTICAL_NORMAL_THRESHOLD = 0.7071


def compute_fine_normal_features(normals, areas) -> tuple[float, float, float] | tuple[None, None, None]:
    if normals is None or areas is None:
        return None, None, None
    normals = np.asarray(normals, dtype=np.float64)
    areas = np.asarray(areas, dtype=np.float64)
    if normals.shape[0] == 0 or areas.shape[0] == 0:
        return None, None, None
    total_area = areas.sum()
    if total_area <= 0:
        return None, None, None

    abs_z = np.abs(normals[:, 2])
    vertical_mask = abs_z > VERTICAL_NORMAL_THRESHOLD
    vertical_frac = float((areas * vertical_mask).sum() / total_area)
    horizontal_frac = float((areas * ~vertical_mask).sum() / total_area)

    # Resultant-vector-length planarity: an area-weighted average of unit
    # normals that all point the same way keeps magnitude close to 1 (flat
    # plane); normals scattered across many directions cancel out toward 0
    # (complex/curved surface). Bounded [0, 1] by construction.
    weighted_sum = (normals * areas[:, None]).sum(axis=0)
    planarity = float(np.linalg.norm(weighted_sum) / total_area)

    return vertical_frac, horizontal_frac, planarity


def main():
    records = storage.list_labels()
    print(f"{len(records)} label records found.")

    updated = 0
    skipped_no_geometry = 0
    skipped_already_done = 0
    failed = 0

    for r in records:
        if all(r.get(f) is not None for f in NEW_FEATURE_NAMES):
            skipped_already_done += 1
            continue

        npz_rel = r.get("geometry_npz_path")
        if not npz_rel:
            skipped_no_geometry += 1
            continue

        try:
            arrays = storage.load_mesh_arrays(npz_rel)
        except Exception as e:
            print(f"  {r['key']}: failed to load .npz ({e}), leaving as-is")
            failed += 1
            continue

        normals = arrays.get("fine_face_normals")
        areas = arrays.get("fine_face_areas")
        vertical_frac, horizontal_frac, planarity = compute_fine_normal_features(normals, areas)
        if vertical_frac is None:
            skipped_no_geometry += 1
            continue

        tabular = {k: v for k, v in r.items() if k not in ("key", "model_id", "source_filename", "global_id", "label", "classified_at", "geometry_npz_path")}
        tabular["fine_normal_vertical_frac"] = vertical_frac
        tabular["fine_normal_horizontal_frac"] = horizontal_frac
        tabular["fine_normal_planarity"] = planarity

        storage.append_label_record(
            r["model_id"], r["source_filename"], r["global_id"], r["label"],
            tabular, storage.npz_path_for(r["source_filename"], r["global_id"]),
        )
        updated += 1

    print(f"\nUpdated: {updated}, already had features: {skipped_already_done}, "
          f"no usable geometry: {skipped_no_geometry}, failed: {failed}")


if __name__ == "__main__":
    main()

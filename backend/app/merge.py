"""Combines several elements' geometry + tabular features into one
synthetic merged entity - for when a single physical component got split
into multiple IFC entities in the source model (a common export artifact
for arrayed/segmented elements: a row of piles, a girder cut at joints,
etc.), and labeling the fragments individually would mean every fragment's
shape/size features describe a piece, not the whole.

Only geometry-derived tabular fields are recomputed from the combined mesh
(vertex/face counts, surface area, volume, OBB, aspect ratios, shape type/
orientation, fine-geometry sample) - everything else (category, hierarchy,
quantities, relationships, location) is carried over from the first
constituent element, since there's no principled way to combine e.g. two
different IfcClasses or material names. merged_count/merged_source_global_ids
are added so a merged record is traceable back to what it was built from."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from app.extraction.fine_geometry import extract_fine_geometry_from_arrays
from app.extraction.geometry import extract_geometry_from_arrays


def merged_global_id(global_ids: list[str]) -> str:
    """Deterministic synthetic id for a given set of constituent elements,
    independent of the order they were selected in."""
    joined = ",".join(sorted(global_ids))
    return "MERGED-" + hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def merge_elements(parts: list[dict[str, Any]], source_global_ids: list[str]) -> dict[str, Any]:
    """parts: one {"tabular": {...}, "geometry_arrays": {...}} per
    constituent element, same shape as extract_all()'s return value.
    Returns the same shape, for the combined entity."""
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    offset = 0
    for p in parts:
        verts = np.asarray(p["geometry_arrays"].get("verts", []), dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(p["geometry_arrays"].get("faces", []), dtype=np.int64).reshape(-1, 3)
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        all_verts.append(verts)
        all_faces.append(faces + offset)
        offset += verts.shape[0]

    if all_verts:
        merged_verts = np.concatenate(all_verts, axis=0)
        merged_faces = np.concatenate(all_faces, axis=0)
    else:
        merged_verts = np.zeros((0, 3))
        merged_faces = np.zeros((0, 3), dtype=np.int64)

    geom_tabular, geom_arrays = extract_geometry_from_arrays(
        merged_verts, merged_faces, np.zeros((0, 3))
    )
    fine_tabular, fine_arrays = extract_fine_geometry_from_arrays(merged_verts, merged_faces)

    # Non-geometry fields: representative values from the first constituent
    # (category/hierarchy/quantities/relationships/location all describe a
    # single IFC entity semantically - there's no sound way to merge e.g.
    # two different storey names), minus whatever extract_geometry_from_arrays
    # and extract_fine_geometry_from_arrays just recomputed for real.
    recomputed_keys = set(geom_tabular) | set(fine_tabular)
    base_tabular = dict(parts[0]["tabular"]) if parts else {}
    tabular: dict[str, Any] = {k: v for k, v in base_tabular.items() if k not in recomputed_keys}
    tabular.update(geom_tabular)
    tabular.update(fine_tabular)
    tabular["is_merged"] = True
    tabular["merged_count"] = len(source_global_ids)
    tabular["merged_source_global_ids"] = ",".join(source_global_ids)

    geometry_arrays = {**geom_arrays, **fine_arrays}

    return {"tabular": tabular, "geometry_arrays": geometry_arrays}

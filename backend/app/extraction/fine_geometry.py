"""Category 8 (optional): a face-feature array sampled from the tessellated
mesh - center/normal/area per face, subsampled to a fixed budget. True scale
is preserved (kept separate from any later normalization a model trainer
might apply)."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.config import FINE_GEOMETRY_MAX_FACES
from app.extraction.geometry import _mesh_arrays, _triangle_areas_and_normals


def extract_fine_geometry(shape) -> tuple[dict[str, Any], dict[str, Any]]:
    if shape is None:
        return {"fine_geom_sampled_faces": None}, {}
    try:
        verts, faces, _normals = _mesh_arrays(shape)
    except Exception:
        return {"fine_geom_sampled_faces": None}, {}
    return extract_fine_geometry_from_arrays(verts, faces)


def extract_fine_geometry_from_arrays(verts: np.ndarray, faces: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Same derivation as extract_fine_geometry(shape), starting directly
    from mesh arrays - see extract_geometry_from_arrays' docstring for why
    (app/merge.py has no single shape for a synthetic merged mesh)."""
    tabular: dict[str, Any] = {"fine_geom_sampled_faces": None}
    arrays: dict[str, Any] = {}

    if faces.shape[0] == 0:
        return tabular, arrays

    try:
        areas, face_normals, face_centers = _triangle_areas_and_normals(verts, faces)

        n_faces = faces.shape[0]
        if n_faces > FINE_GEOMETRY_MAX_FACES:
            # Area-weighted sampling without replacement keeps small slivers from
            # dominating (or vanishing from) the fixed-size sample.
            weights = areas / areas.sum() if areas.sum() > 0 else None
            rng = np.random.default_rng(seed=0)
            idx = rng.choice(n_faces, size=FINE_GEOMETRY_MAX_FACES, replace=False, p=weights)
        else:
            idx = np.arange(n_faces)

        tabular["fine_geom_sampled_faces"] = int(len(idx))
        arrays["fine_face_centers"] = face_centers[idx].astype(np.float32)
        arrays["fine_face_normals"] = face_normals[idx].astype(np.float32)
        arrays["fine_face_areas"] = areas[idx].astype(np.float32)
    except Exception:
        pass

    return tabular, arrays

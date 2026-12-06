"""Category 1: exact geometry via ifcopenshell.geom.create_shape().

vertex/edge/face count, surface area, volume (if closed), OBB
length/width/height, aspect ratios.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import ifcopenshell
import ifcopenshell.geom as geom

SETTINGS = geom.settings()
SETTINGS.set("use-world-coords", True)
SETTINGS.set("weld-vertices", True)
SETTINGS.set("no-normals", False)


def try_create_shape(element):
    """Returns an ifcopenshell shape object, or None if the element has no
    (or an un-triangulable) Representation."""
    try:
        if getattr(element, "Representation", None) is None:
            return None
        return geom.create_shape(SETTINGS, element)
    except Exception:
        return None


def _mesh_arrays(shape):
    verts = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
    faces = np.array(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
    try:
        normals = np.array(shape.geometry.normals, dtype=np.float64).reshape(-1, 3)
    except Exception:
        normals = np.zeros((0, 3), dtype=np.float64)
    return verts, faces, normals


def _triangle_areas_and_normals(verts: np.ndarray, faces: np.ndarray):
    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        face_normals = cross / (2.0 * areas[:, None])
    face_normals = np.nan_to_num(face_normals)
    centers = (a + b + c) / 3.0
    return areas, face_normals, centers


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    # Divergence theorem over the triangulated surface, relative to the origin.
    vol = np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0
    return abs(float(vol))


def _is_watertight(faces: np.ndarray) -> bool:
    edges = np.concatenate(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ],
        axis=0,
    )
    undirected = np.sort(edges, axis=1)
    _, counts = np.unique(undirected, axis=0, return_counts=True)
    return bool(len(counts) > 0 and np.all(counts == 2))


def _edge_count(faces: np.ndarray) -> int:
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    undirected = np.sort(edges, axis=1)
    unique_edges = np.unique(undirected, axis=0)
    return int(len(unique_edges))


def _oriented_bounding_box(verts: np.ndarray):
    """PCA-based OBB. Approximate (not the minimal-volume OBB) but fast and
    stable, and sufficient as an ML feature signal.

    Returns (center, axes, extents) where axes[:, i] is the unit direction of
    extents[i] - i.e. axes and extents are sorted together, descending, so
    axes[:, 0] is always the long axis and axes[:, 2] the thinnest."""
    center = verts.mean(axis=0)
    centered = verts - center
    cov = np.cov(centered.T)
    _eigvals, eigvecs = np.linalg.eigh(cov)
    projected = centered @ eigvecs
    mins = projected.min(axis=0)
    maxs = projected.max(axis=0)
    extents = maxs - mins
    order = np.argsort(extents)[::-1]
    axes = eigvecs[:, order]
    extents_sorted = extents[order]
    return center, axes, extents_sorted


# Ratio above which an OBB dimension is considered meaningfully larger than
# the next one down - used to tell "this is a linear member" (column, beam)
# from "this is a flat plate" (wall, slab) from "this is roughly a block".
_SHAPE_RATIO_THRESHOLD = 2.5
# Dot-product-with-Z magnitude above which an axis counts as "vertical" /
# below which it counts as "horizontal"; the band in between is "other"
# (sloped/diagonal members - ramps, inclined struts, pitched roofs).
_VERTICAL_DOT = 0.75
_HORIZONTAL_DOT = 0.25
_GLOBAL_Z = np.array([0.0, 0.0, 1.0])


def _axis_alignment(dot: float) -> str:
    if dot >= _VERTICAL_DOT:
        return "vertical"
    if dot <= _HORIZONTAL_DOT:
        return "horizontal"
    return "other"


def _classify_orientation(axes: np.ndarray, extents: np.ndarray) -> dict[str, Any]:
    """Category 1 addition: vertical / horizontal / other, derived from the
    OBB. The relevant axis depends on the element's shape:
      - elongated (column, pile, beam, girder): orientation follows the long
        axis - vertical if it points up/down, horizontal if it lies flat.
      - planar (wall, slab, roof): orientation follows the *normal* (the
        thinnest axis) - a plane whose normal points up/down is lying flat
        ("horizontal", e.g. a slab); a plane whose normal is horizontal is
        standing up ("vertical", e.g. a wall). A sloped roof's normal sits
        between the two, so it correctly falls out as "other".
      - blocky (no dimension clearly dominates): orientation isn't a
        meaningful signal, so it's reported as "other"."""
    length, width, height = (float(x) for x in extents)

    # Flatness is checked first: a long *and* thin wall (e.g. length >> width
    # >> height, which satisfies both ratios) is still fundamentally a plate,
    # not a rod - what makes it a wall is its thinness, not its span.
    is_planar = height > 1e-9 and (width / height) > _SHAPE_RATIO_THRESHOLD
    is_elongated = (not is_planar) and width > 1e-9 and (length / width) > _SHAPE_RATIO_THRESHOLD

    if is_elongated:
        shape_type = "elongated"
        long_dot = abs(float(np.dot(axes[:, 0], _GLOBAL_Z)))
        orientation = _axis_alignment(long_dot)
    elif is_planar:
        shape_type = "planar"
        normal_dot = abs(float(np.dot(axes[:, 2], _GLOBAL_Z)))
        # Inverted vs. the elongated case: a vertical normal means the plane
        # itself lies flat (horizontal), and vice versa.
        normal_alignment = _axis_alignment(normal_dot)
        orientation = (
            "horizontal" if normal_alignment == "vertical"
            else "vertical" if normal_alignment == "horizontal"
            else "other"
        )
    else:
        shape_type = "blocky"
        orientation = "other"

    return {"geom_shape_type": shape_type, "geom_orientation": orientation}


def _empty_geometry_tabular() -> dict[str, Any]:
    return {
        "geom_vertex_count": None,
        "geom_edge_count": None,
        "geom_face_count": None,
        "geom_surface_area": None,
        "geom_volume": None,
        "geom_is_watertight": None,
        "geom_obb_length": None,
        "geom_obb_width": None,
        "geom_obb_height": None,
        "geom_aspect_length_width": None,
        "geom_aspect_width_height": None,
        "geom_aspect_length_height": None,
        "geom_aabb_dx": None,
        "geom_aabb_dy": None,
        "geom_aabb_dz": None,
        "geom_shape_type": None,
        "geom_orientation": None,
    }


def extract_geometry(shape) -> tuple[dict[str, Any], dict[str, Any]]:
    if shape is None:
        return _empty_geometry_tabular(), {}
    try:
        verts, faces, normals = _mesh_arrays(shape)
    except Exception:
        return _empty_geometry_tabular(), {}
    return extract_geometry_from_arrays(verts, faces, normals)


def extract_geometry_from_arrays(
    verts: np.ndarray, faces: np.ndarray, normals: np.ndarray
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Same derivation as extract_geometry(shape), starting directly from
    mesh arrays instead of a live ifcopenshell shape. Used both by
    extract_geometry() above and by app/merge.py, which combines several
    elements' arrays into one synthetic mesh with no single underlying
    shape to call create_shape() on."""
    tabular = _empty_geometry_tabular()
    arrays: dict[str, Any] = {}

    if verts.shape[0] == 0 or faces.shape[0] == 0:
        return tabular, arrays

    try:
        areas, face_normals, face_centers = _triangle_areas_and_normals(verts, faces)
        is_watertight = _is_watertight(faces)

        tabular["geom_vertex_count"] = int(verts.shape[0])
        tabular["geom_face_count"] = int(faces.shape[0])
        tabular["geom_edge_count"] = _edge_count(faces)
        tabular["geom_surface_area"] = float(areas.sum())
        tabular["geom_is_watertight"] = bool(is_watertight)
        tabular["geom_volume"] = _signed_volume(verts, faces) if is_watertight else None

        center, axes, extents = _oriented_bounding_box(verts)
        length, width, height = (float(x) for x in extents)
        tabular["geom_obb_length"] = length
        tabular["geom_obb_width"] = width
        tabular["geom_obb_height"] = height
        tabular["geom_aspect_length_width"] = (length / width) if width > 1e-9 else None
        tabular["geom_aspect_width_height"] = (width / height) if height > 1e-9 else None
        tabular["geom_aspect_length_height"] = (length / height) if height > 1e-9 else None
        tabular.update(_classify_orientation(axes, extents))

        aabb_min = verts.min(axis=0)
        aabb_max = verts.max(axis=0)
        dx, dy, dz = (aabb_max - aabb_min).tolist()
        tabular["geom_aabb_dx"] = float(dx)
        tabular["geom_aabb_dy"] = float(dy)
        tabular["geom_aabb_dz"] = float(dz)

        arrays["verts"] = verts.astype(np.float32)
        arrays["faces"] = faces.astype(np.int32)
        arrays["normals"] = normals.astype(np.float32) if normals.shape[0] else np.zeros((0, 3), np.float32)
        arrays["obb_center"] = center.astype(np.float32)
        arrays["obb_axes"] = axes.astype(np.float32)
        arrays["obb_extents"] = np.array(extents, dtype=np.float32)
    except Exception:
        pass

    return tabular, arrays

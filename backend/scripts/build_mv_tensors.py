"""Builds 18-canonical-view depth images per element, for the MVCNN
architecture (multi-view CNN - a classic alternative to point-cloud/mesh
representations that sidesteps 3D convolutions by reducing 3D shape
classification to a 2D-CNN-plus-view-pooling problem).

No renderer/rasterizer is available in this environment, so each view is
built directly from a dense surface point sample (reusing the same
normalize+sample approach as build_voxel_tensors.py) rather than real
triangle rendering: points are binned into a RESxRES grid along the two
axes perpendicular to the view direction, and the pixel value is the max
coordinate along the viewing axis among points landing in that cell - i.e.
a genuine orthographic DEPTH buffer (nearest-surface-to-viewer per pixel),
just assembled by binning instead of rasterizing triangles. Empty cells (no
surface visible from that angle) get background value 0; depth values are
rescaled to (0, 1] so "closer to the viewer" is brighter, 0 is background -
the same convention real depth-map MVCNN implementations use.

18 views = 6 azimuths x 3 elevation angles (originally just 6, axis-aligned
- see FusionNetMV's "Origin" note in report/report.tex for why this grew):
azimuths 0/60/120/180/240/300 degrees around the vertical (Z) axis, each
repeated at 3 elevations (-45, 0, +45 degrees) - a ring of 6 views straight
on, plus the same 6 directions tilted up and down, rather than only ever
looking perfectly level. The +-45 degree rings are what actually changed
accuracy here: the original 6-view (axis-aligned, single elevation) design
was blind to corner/edge structure (e.g. a chamfered vs. square column
cross-section) that only shows up from an oblique angle. Every view uses
the same general oblique-direction projection (_view_basis + render_view)
instead of a special-cased axis-index version - at elevation 0 and azimuth
0/90/180/270 this reduces to exactly the original +-X/+-Y face views, just
derived from the general formula rather than hand-indexed.

Writes data/dataset/training/tensors/{train,test}_mv.npz with keys:
  views (N, 18, RESOLUTION, RESOLUTION, 1), labels (N,), keys (N,)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app import storage
from app.config import DATASET_DIR

RESOLUTION = 32
N_SAMPLE_POINTS = 8192
OUT_DIR = DATASET_DIR / "training" / "tensors"
MANIFEST_PATH = DATASET_DIR / "training" / "manifest.json"
SEED = 42

AZIMUTHS_DEG = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
ELEVATIONS_DEG = [-45.0, 0.0, 45.0]


def _spherical_direction(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)


# 18 unit view directions: 6 azimuths x 3 elevations. Order is fixed
# (elevation-major, then azimuth) so every element's views.npz column index
# means the same physical direction - elclassify/geometry_tensors.py's
# VIEW_DIRECTIONS must stay in this exact order too.
VIEW_DIRECTIONS = [_spherical_direction(el, az) for el in ELEVATIONS_DEG for az in AZIMUTHS_DEG]
N_VIEWS = len(VIEW_DIRECTIONS)  # 18


def _view_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal (right, up) image-plane basis for a view looking along
    `direction` (camera positioned out along +direction, looking back at
    the origin). World Z is the up-hint except at the (never-hit here,
    since |elevation| < 90) pole where direction is parallel to it."""
    up_hint = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(direction, up_hint)) > 0.999:
        up_hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(up_hint, direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    return right, up


def normalize_mesh(verts: np.ndarray) -> np.ndarray:
    center = verts.mean(axis=0)
    centered = verts - center
    max_sq = np.sum(centered ** 2, axis=1).max()
    scale = np.sqrt(max_sq) if max_sq > 1e-12 else 1.0
    return centered / scale


def face_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v1, v2, v3 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cross = np.cross(v2 - v1, v3 - v1)
    return 0.5 * np.linalg.norm(cross, axis=1)


def sample_dense_points(verts: np.ndarray, faces: np.ndarray, areas: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    probs = areas / areas.sum() if areas.sum() > 0 else None
    face_idx = rng.choice(len(faces), size=n, p=probs)
    v1, v2, v3 = verts[faces[face_idx, 0]], verts[faces[face_idx, 1]], verts[faces[face_idx, 2]]
    u = rng.random((n, 1))
    v = rng.random((n, 1))
    flip = (u + v) > 1
    u[flip] = 1 - u[flip]
    v[flip] = 1 - v[flip]
    w = 1 - u - v
    return (v1 * u + v2 * v + v3 * w).astype(np.float32)


def render_view(points: np.ndarray, direction: np.ndarray, right: np.ndarray, up: np.ndarray, resolution: int) -> np.ndarray:
    # Points live in a radius-1 ball (normalize_mesh), and direction/right/up
    # are unit vectors, so every projection below already lands in [-1, 1] -
    # no per-view rescaling needed, same as the original axis-aligned version.
    depth = points @ direction
    pa = np.clip(((points @ right + 1.0) / 2.0 * resolution).astype(np.int64), 0, resolution - 1)
    pb = np.clip(((points @ up + 1.0) / 2.0 * resolution).astype(np.int64), 0, resolution - 1)
    flat_idx = pa * resolution + pb

    buf = np.full(resolution * resolution, -2.0, dtype=np.float32)
    np.maximum.at(buf, flat_idx, depth)
    occupied = buf > -1.5
    # rescale occupied depths [-1, 1] -> (0, 1], background -> 0
    img = np.where(occupied, (buf + 1.0) / 2.0 * 0.9 + 0.1, 0.0)
    return img.reshape(resolution, resolution).astype(np.float32)


def build_views(points: np.ndarray, resolution: int) -> np.ndarray:
    views = []
    for direction in VIEW_DIRECTIONS:
        right, up = _view_basis(direction)
        views.append(render_view(points, direction, right, up, resolution))
    return np.stack(views, axis=0)[..., None]  # (18, res, res, 1)


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    rng = np.random.default_rng(SEED)

    train_keys = set(np.load(OUT_DIR / "train.npz", allow_pickle=True)["keys"].tolist())
    test_keys = set(np.load(OUT_DIR / "test.npz", allow_pickle=True)["keys"].tolist())

    by_key = {m["key"]: m for m in manifest}

    for split_name, key_set in [("train", train_keys), ("test", test_keys)]:
        views_out, labels_out, keys_out = [], [], []
        for key in key_set:
            entry = by_key[key]
            try:
                mesh = storage.load_mesh_arrays(entry["geometry_npz_path"])
            except FileNotFoundError:
                print(f"SKIP (npz file missing on disk): {key}")
                continue
            if "verts" not in mesh or "faces" not in mesh:
                print(f"SKIP (empty/missing npz, no verts or faces stored): {key}")
                continue
            verts = np.array(mesh["verts"], dtype=np.float64)
            faces = np.array(mesh["faces"], dtype=np.int64)
            if verts.shape[0] == 0 or faces.shape[0] == 0:
                print(f"SKIP (no geometry): {key}")
                continue

            verts_n = normalize_mesh(verts)
            areas = face_areas(verts_n, faces)
            points = sample_dense_points(verts_n, faces, areas, N_SAMPLE_POINTS, rng)
            views_out.append(build_views(points, RESOLUTION))
            labels_out.append(entry["label"])
            keys_out.append(key)

        out_path = OUT_DIR / f"{split_name}_mv.npz"
        np.savez_compressed(
            out_path,
            views=np.stack(views_out),
            labels=np.array(labels_out),
            keys=np.array(keys_out),
        )
        print(f"{split_name}: {len(views_out)} elements -> {out_path}")


if __name__ == "__main__":
    main()

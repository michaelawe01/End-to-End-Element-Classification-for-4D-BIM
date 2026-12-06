"""Builds 6-canonical-view depth images per element, for the MVCNN
architecture (multi-view CNN - a classic alternative to point-cloud/mesh
representations that sidesteps 3D convolutions by reducing 3D shape
classification to a 2D-CNN-plus-view-pooling problem).

No renderer/rasterizer is available in this environment, so each view is
built directly from a dense surface point sample (reusing the same
normalize+sample approach as build_voxel_tensors.py) rather than real
triangle rendering: points are binned into a RESxRES grid along the two
axes perpendicular to the view direction, and the pixel value is the
max (or min, for the "negative" views) coordinate along the viewing axis
among points landing in that cell - i.e. a genuine orthographic DEPTH
buffer (nearest-surface-to-viewer per pixel), just assembled by binning
instead of rasterizing triangles. Empty cells (no surface visible from that
angle) get background value 0; depth values are rescaled to (0, 1] so
"closer to the viewer" is brighter, 0 is background - the same convention
real depth-map MVCNN implementations use.

The 6 views are +X/-X, +Y/-Y, +Z/-Z (looking along each axis from both
directions), which is enough to distinguish e.g. a Wall's flat broad faces
from a Column's elongated vertical profile from a Beam's elongated
horizontal profile - exactly the shape cues geom_shape_type/geom_orientation
already hand-engineer, but let a CNN learn its own features from instead.

Writes data/dataset/training/tensors/{train,test}_mv.npz with keys:
  views (N, 6, RESOLUTION, RESOLUTION, 1), labels (N,), keys (N,)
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

# (viewing_axis, plane_axis_a, plane_axis_b, take_max)
VIEW_DEFS = [
    (0, 1, 2, True),   # +X: looking in -X direction, nearest surface has max x
    (0, 1, 2, False),  # -X: looking in +X direction, nearest surface has min x
    (1, 0, 2, True),   # +Y
    (1, 0, 2, False),  # -Y
    (2, 0, 1, True),   # +Z
    (2, 0, 1, False),  # -Z
]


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


def render_view(points: np.ndarray, view_axis: int, plane_a: int, plane_b: int, take_max: bool, resolution: int) -> np.ndarray:
    # Bin onto the 2D plane (coords in [-1, 1] -> pixel index in [0, res-1])
    pa = np.clip(((points[:, plane_a] + 1.0) / 2.0 * resolution).astype(np.int64), 0, resolution - 1)
    pb = np.clip(((points[:, plane_b] + 1.0) / 2.0 * resolution).astype(np.int64), 0, resolution - 1)
    flat_idx = pa * resolution + pb
    depth = points[:, view_axis]  # in [-1, 1]

    if take_max:
        buf = np.full(resolution * resolution, -2.0, dtype=np.float32)
        np.maximum.at(buf, flat_idx, depth)
        occupied = buf > -1.5
        # rescale occupied depths [-1, 1] -> (0, 1], background -> 0
        img = np.where(occupied, (buf + 1.0) / 2.0 * 0.9 + 0.1, 0.0)
    else:
        buf = np.full(resolution * resolution, 2.0, dtype=np.float32)
        np.minimum.at(buf, flat_idx, depth)
        occupied = buf < 1.5
        # closer to viewer (more negative) should be brighter -> flip sign
        img = np.where(occupied, (1.0 - buf) / 2.0 * 0.9 + 0.1, 0.0)

    return img.reshape(resolution, resolution).astype(np.float32)


def build_views(points: np.ndarray, resolution: int) -> np.ndarray:
    views = [render_view(points, *view_def, resolution) for view_def in VIEW_DEFS]
    return np.stack(views, axis=0)[..., None]  # (6, res, res, 1)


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
            mesh = storage.load_mesh_arrays(entry["geometry_npz_path"])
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

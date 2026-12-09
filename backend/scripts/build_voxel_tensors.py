"""Builds a fixed-resolution binary occupancy voxel grid per element, for
the VoxelCNN architecture - a different inductive bias than the point-cloud
/ mesh-face representations (volumetric rather than surface-based).

Each mesh is normalized the same way as build_geometry_tensors.py (centered,
scaled to the unit sphere), then densely surface-sampled (8192 points - far
denser than the 512-point cloud used elsewhere, since voxelization needs
enough samples to fill a 32^3 grid without leaving real surface cells empty)
and binned into a RESOLUTION^3 occupancy grid: 1 if any sample point falls
in that cell, 0 otherwise. This is boundary/surface voxelization (not a
solid fill) - standard for shape classification (e.g. ShapeNet/VoxNet), and
sufficient for distinguishing blocky vs. thin vs. elongated elements.

Writes data/dataset/training/tensors/{train,test}_voxel.npz with keys:
  voxels (N, RESOLUTION, RESOLUTION, RESOLUTION, 1), labels (N,), keys (N,)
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


def voxelize(points: np.ndarray, resolution: int) -> np.ndarray:
    """points in [-1, 1]^3 (unit-sphere normalized) -> (res, res, res, 1) occupancy."""
    idx = np.clip(((points + 1.0) / 2.0 * resolution).astype(np.int64), 0, resolution - 1)
    grid = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
    return grid[..., None]


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    rng = np.random.default_rng(SEED)

    # Reuse the exact train/test split already cached by build_geometry_tensors.py
    train_keys = set(np.load(OUT_DIR / "train.npz", allow_pickle=True)["keys"].tolist())
    test_keys = set(np.load(OUT_DIR / "test.npz", allow_pickle=True)["keys"].tolist())

    by_key = {m["key"]: m for m in manifest}

    for split_name, key_set in [("train", train_keys), ("test", test_keys)]:
        voxels_out, labels_out, keys_out = [], [], []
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
            voxels_out.append(voxelize(points, RESOLUTION))
            labels_out.append(entry["label"])
            keys_out.append(key)

        out_path = OUT_DIR / f"{split_name}_voxel.npz"
        np.savez_compressed(
            out_path,
            voxels=np.stack(voxels_out),
            labels=np.array(labels_out),
            keys=np.array(keys_out),
        )
        print(f"{split_name}: {len(voxels_out)} elements -> {out_path}")


if __name__ == "__main__":
    main()

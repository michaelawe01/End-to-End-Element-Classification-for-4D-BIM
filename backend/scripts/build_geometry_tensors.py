"""Builds fixed-size geometry tensors for the two geometry-learning
architectures, from the verts/faces already stored in each classified
element's NPZ (no re-extraction from IFC needed).

Two representations, inspired by (but independently implemented from) the
IFCNet DGCNN/MeshNet papers:

  - point cloud: N_POINTS=2048 xyz points, area-weighted-sampled from the
    mesh surface, centered + scaled to the unit sphere.
  - mesh faces: N_FACES=2048 rows of [center(3), corner0..2(9), normal(3)]
    = 15 features, plus a (2048, 3) face-adjacency index array (which face
    shares an edge with which). Meshes with more faces are area-weighted
    subsampled (adjacency recomputed on the subsample); meshes with fewer
    are padded by duplicating random existing faces (a real face's
    neighbor indices stay valid since padding only appends, never removes).

Writes one cache file per split:
  data/dataset/training/tensors/{train,test}.npz
  with keys: points (N,2048,3), faces (N,2048,15), neighbors (N,2048,3),
  labels (N,), keys (N,) [the element key, for traceability]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.model_selection import train_test_split

from app import storage
from app.config import DATASET_DIR

N_POINTS = 512  # Tested 1024 (see backend/report/report.tex "Resolution experiment"): memory-safe (~5.4GB
# peak) but only improved 2 of 3 point-cloud architectures, by 0.4-0.7 points, at ~2x training time. Reverted.
N_FACES = 512  # Tested 2048: memory-safe (~5.5GB peak, faces scale O(N) not O(N^2) like points) but only
# improved 1 of 4 face-input architectures, by 0.4 points, at ~4-5x training time. Reverted - not worth it.
OUT_DIR = DATASET_DIR / "training" / "tensors"
MANIFEST_PATH = DATASET_DIR / "training" / "manifest.json"
SEED = 42


def normalize_mesh(verts: np.ndarray) -> np.ndarray:
    center = verts.mean(axis=0)
    centered = verts - center
    max_sq = np.sum(centered ** 2, axis=1).max()
    scale = np.sqrt(max_sq) if max_sq > 1e-12 else 1.0
    return centered / scale


def face_geometry(verts: np.ndarray, faces: np.ndarray):
    v1, v2, v3 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    centers = (v1 + v2 + v3) / 3.0
    cross = np.cross(v2 - v1, v3 - v1)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        normals = cross / (2.0 * areas[:, None])
    normals = np.nan_to_num(normals)
    corners = np.concatenate([v1, v2, v3], axis=1)  # (M, 9)
    return centers, corners, normals, areas


def sample_point_cloud(verts: np.ndarray, faces: np.ndarray, areas: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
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


def compute_adjacency(faces: np.ndarray) -> np.ndarray:
    """neighbors[i, e] = index of the face sharing edge e of face i, or i
    itself if the edge has no other face (mesh boundary)."""
    m = faces.shape[0]
    neighbors = np.tile(np.arange(m)[:, None], (1, 3))
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    edge_defs = [(0, 1), (1, 2), (2, 0)]
    for i in range(m):
        for e, (a, b) in enumerate(edge_defs):
            va, vb = int(faces[i, a]), int(faces[i, b])
            key = (va, vb) if va < vb else (vb, va)
            edge_to_faces.setdefault(key, []).append((i, e))
    for key, occurrences in edge_to_faces.items():
        if len(occurrences) == 2:
            (i1, e1), (i2, e2) = occurrences
            neighbors[i1, e1] = i2
            neighbors[i2, e2] = i1
        # len==1: boundary edge, leave self-reference. len>2: non-manifold,
        # first-come pairing is an acceptable approximation.
    return neighbors


def build_mesh_tensor(verts: np.ndarray, faces: np.ndarray, rng: np.random.Generator):
    centers, corners, normals, areas = face_geometry(verts, faces)
    m = faces.shape[0]

    if m > N_FACES:
        # Area-weighted sampling needs at least N_FACES nonzero-probability
        # faces to pick from without replacement - meshes with lots of
        # degenerate (zero-area) triangles fall back to uniform sampling.
        nonzero = np.count_nonzero(areas)
        probs = areas / areas.sum() if areas.sum() > 0 and nonzero >= N_FACES else None
        keep = rng.choice(m, size=N_FACES, replace=False, p=probs)
        faces_kept = faces[keep]
        centers, corners, normals = centers[keep], corners[keep], normals[keep]
        neighbor_idx = compute_adjacency(faces_kept)
        face_feat = np.concatenate([centers, corners, normals], axis=1).astype(np.float32)
        return face_feat, neighbor_idx.astype(np.int32)

    neighbor_idx = compute_adjacency(faces)
    face_feat = np.concatenate([centers, corners, normals], axis=1).astype(np.float32)

    if m < N_FACES:
        pad_n = N_FACES - m
        pad_src = rng.integers(0, m, size=pad_n)
        face_feat = np.concatenate([face_feat, face_feat[pad_src]], axis=0)
        neighbor_idx = np.concatenate([neighbor_idx, neighbor_idx[pad_src]], axis=0)

    return face_feat.astype(np.float32), neighbor_idx.astype(np.int32)


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    rng = np.random.default_rng(SEED)

    keys = [m["key"] for m in manifest]
    labels = [m["label"] for m in manifest]
    train_idx, test_idx = train_test_split(
        np.arange(len(manifest)), test_size=0.2, random_state=SEED, stratify=labels
    )

    for split_name, idxs in [("train", train_idx), ("test", test_idx)]:
        points_out, faces_out, neighbors_out, labels_out, keys_out = [], [], [], [], []
        for i in idxs:
            entry = manifest[i]
            try:
                mesh = storage.load_mesh_arrays(entry["geometry_npz_path"])
            except FileNotFoundError:
                print(f"SKIP (npz file missing on disk): {entry['key']}")
                continue
            if "verts" not in mesh or "faces" not in mesh:
                print(f"SKIP (empty/missing npz, no verts or faces stored): {entry['key']}")
                continue
            verts = np.array(mesh["verts"], dtype=np.float64)
            faces = np.array(mesh["faces"], dtype=np.int64)
            if verts.shape[0] == 0 or faces.shape[0] == 0:
                print(f"SKIP (no geometry): {entry['key']}")
                continue

            verts_n = normalize_mesh(verts)
            _, _, _, areas = face_geometry(verts_n, faces)
            points = sample_point_cloud(verts_n, faces, areas, N_POINTS, rng)
            face_feat, neighbor_idx = build_mesh_tensor(verts_n, faces, rng)

            points_out.append(points)
            faces_out.append(face_feat)
            neighbors_out.append(neighbor_idx)
            labels_out.append(entry["label"])
            keys_out.append(entry["key"])

        out_path = OUT_DIR / f"{split_name}.npz"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            points=np.stack(points_out),
            faces=np.stack(faces_out),
            neighbors=np.stack(neighbors_out),
            labels=np.array(labels_out),
            keys=np.array(keys_out),
        )
        print(f"{split_name}: {len(points_out)} elements -> {out_path}")


if __name__ == "__main__":
    main()

"""Per-element point-cloud / mesh-face tensor builder for inference.

Mirrors buvisdata-backend's scripts/build_geometry_tensors.py exactly - the
algorithm (normalize, area-weighted sample, face-adjacency) and the
N_POINTS/N_FACES constants must match training, since PointEdgeNet/
MeshFaceNet/MeshGAT/FusionNet/MetricEmbeddingNet were all trained on
tensors built this way. Unlike training, there's no fixed SEED here - any
representative random surface sample gives an equivalent prediction, and
run-to-run reproducibility isn't a requirement at inference time.

Pure numpy, no dependency on the buvisdata backend - this module alone is
enough to turn a mesh (verts, faces) into model-ready tensors.
"""
from __future__ import annotations

import numpy as np

N_POINTS = 512
N_FACES = 512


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
    corners = np.concatenate([v1, v2, v3], axis=1)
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
    return neighbors


def build_mesh_tensor(verts: np.ndarray, faces: np.ndarray, rng: np.random.Generator):
    centers, corners, normals, areas = face_geometry(verts, faces)
    m = faces.shape[0]

    if m > N_FACES:
        probs = areas / areas.sum() if areas.sum() > 0 else None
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


def build_point_tensor(verts: np.ndarray, faces: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    _, _, _, areas = face_geometry(verts, faces)
    return sample_point_cloud(verts, faces, areas, N_POINTS, rng)

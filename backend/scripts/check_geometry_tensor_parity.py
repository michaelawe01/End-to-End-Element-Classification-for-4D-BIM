"""Guards against silent drift between this backend's geometry-tensor
builder (scripts/build_geometry_tensors.py, used at training time) and
elclassify's hand-mirrored copy (elclassify/elclassify/geometry_tensors.py,
used at inference time). The two are deliberately separate modules -
elclassify's copy is pure numpy with zero backend dependency by design (see
its own docstring) - so nothing enforces they stay identical except running
this.

Builds a small synthetic mesh, runs it through both implementations with the
same seed, and asserts every intermediate array matches exactly. A mismatch
here means PointEdgeNet/MeshFaceNet/MeshGAT/FusionNet/MetricEmbeddingNet
would be *silently* fed differently-shaped-or-valued tensors at inference
than they were trained on - wrong predictions with no error, not a crash.
Run this after touching either file, and as part of verifying any training
pipeline change."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "elclassify"))

import numpy as np

import scripts.build_geometry_tensors as backend_gt
import elclassify.geometry_tensors as elc_gt


def make_synthetic_mesh(n_verts=37, n_faces=61, seed=42):
    rng = np.random.default_rng(seed)
    verts = rng.normal(size=(n_verts, 3)).astype(np.float64)
    faces = rng.integers(0, n_verts, size=(n_faces, 3)).astype(np.int64)
    return verts, faces


def main():
    assert backend_gt.N_POINTS == elc_gt.N_POINTS, (backend_gt.N_POINTS, elc_gt.N_POINTS)
    assert backend_gt.N_FACES == elc_gt.N_FACES, (backend_gt.N_FACES, elc_gt.N_FACES)
    print(f"N_POINTS match: {backend_gt.N_POINTS}, N_FACES match: {backend_gt.N_FACES}")

    verts, faces = make_synthetic_mesh()

    n1 = backend_gt.normalize_mesh(verts)
    n2 = elc_gt.normalize_mesh(verts)
    np.testing.assert_array_equal(n1, n2)
    print("normalize_mesh: identical")

    c1, co1, nr1, a1 = backend_gt.face_geometry(n1, faces)
    c2, co2, nr2, a2 = elc_gt.face_geometry(n2, faces)
    for name, x, y in [("centers", c1, c2), ("corners", co1, co2), ("normals", nr1, nr2), ("areas", a1, a2)]:
        np.testing.assert_array_equal(x, y)
    print("face_geometry: identical")

    adj1 = backend_gt.compute_adjacency(faces)
    adj2 = elc_gt.compute_adjacency(faces)
    np.testing.assert_array_equal(adj1, adj2)
    print("compute_adjacency: identical")

    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    mesh1 = backend_gt.build_mesh_tensor(n1, faces, rng1)
    mesh2 = elc_gt.build_mesh_tensor(n2, faces, rng2)
    np.testing.assert_array_equal(mesh1[0], mesh2[0])
    np.testing.assert_array_equal(mesh1[1], mesh2[1])
    print("build_mesh_tensor: identical")

    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    pts1 = backend_gt.sample_point_cloud(n1, faces, a1, backend_gt.N_POINTS, rng1)
    pts2 = elc_gt.build_point_tensor(n2, faces, rng2)
    np.testing.assert_array_equal(pts1, pts2)
    print("point sampling: identical")

    print("\nPARITY OK - elclassify's inference-time tensors match backend's training-time tensors.")


if __name__ == "__main__":
    main()

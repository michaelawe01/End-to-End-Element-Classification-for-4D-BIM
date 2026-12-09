"""Elclassify - the standalone, pluggable classification engine.

Reuses buvisdata-backend's feature-extraction code and trained model
artifacts ("use the model as is") via backend_link, but is otherwise a
self-contained library: give it a model name and an IFC file path, get
back a predicted class (+confidence) per element. No FastAPI, no SQLite,
no dependency on the BuvisDataExtractor web app's UI or database.

Geometry-based models (mesh/mesh_tabular/mesh_tabular_mv) run on GPU via
PyTorch when available - TensorFlow has no GPU path on native Windows at
all, but a CUDA-enabled PyTorch build does have working GPU access on this
machine, so these were re-trained as PyTorch ports specifically to make
this possible (see backend/training/models_torch.py and
train_geometry_torch.py). The tabular models stay on scikit-learn/CPU -
they get no meaningful benefit from a GPU at this data scale.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from elclassify.backend_link import ensure_backend_on_path
from elclassify.geometry_tensors import build_mesh_tensor, build_mv_tensor, build_point_tensor, normalize_mesh
from elclassify.registry import ModelSpec, get_model_spec, list_models  # noqa: F401 (re-exported)

_BACKEND_PATH = ensure_backend_on_path()

import joblib  # noqa: E402
import ifcopenshell  # noqa: E402
import torch  # noqa: E402

from app.config import DATASET_DIR  # noqa: E402
from app.extraction import extract_all  # noqa: E402
from app.session import ModelSession, _compute_model_context  # noqa: E402
from training.data import build_feature_matrix, make_label_encoder  # noqa: E402
from training.models_torch import (  # noqa: E402
    ContextGNN as TorchContextGNN, FusionNet as TorchFusionNet, FusionNetMV as TorchFusionNetMV,
    MeshFaceNet as TorchMeshFaceNet, MeshGAT as TorchMeshGAT,
    MetricEmbeddingNet as TorchMetricEmbeddingNet, PointEdgeNet as TorchPointEdgeNet,
)
from training.train_context_gnn import build_edge_index  # noqa: E402

DEFAULT_REPORTS_DIR = DATASET_DIR / "training" / "reports"
TORCH_REPORTS_DIR = DEFAULT_REPORTS_DIR / "torch_gpu"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ContextGNN is transductive - inference needs a relationship graph, not
# just a feature vector. There's no cached graph for a brand-new upload, so
# _relationship_edges/_spatial_knn_edges below rebuild one on the fly,
# scoped to this one file's elements (the single-file special case of
# scripts/build_relationship_graph.py's per-source-model edge rule - see
# that script's module docstring for the edge rules themselves).
K_GRAPH_NEIGHBORS = 8


def _relationship_edges(gid_to_element: dict) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()

    def add_edge(gid_a: Optional[str], gid_b: Optional[str]):
        if gid_a and gid_b and gid_a in gid_to_element and gid_b in gid_to_element and gid_a != gid_b:
            edges.add(tuple(sorted((gid_a, gid_b))))

    for gid, el in gid_to_element.items():
        try:
            for rel in getattr(el, "ConnectedTo", ()) or ():
                other = getattr(rel, "RelatedElement", None)
                if other is not None:
                    add_edge(gid, other.GlobalId)
        except Exception:
            pass
        try:
            for rel in getattr(el, "ConnectedFrom", ()) or ():
                other = getattr(rel, "RelatingElement", None)
                if other is not None:
                    add_edge(gid, other.GlobalId)
        except Exception:
            pass
        try:
            for void_rel in getattr(el, "HasOpenings", ()) or ():
                opening = getattr(void_rel, "RelatedOpeningElement", None)
                if opening is None:
                    continue
                for fill_rel in getattr(opening, "HasFillings", ()) or ():
                    filler = getattr(fill_rel, "RelatedBuildingElement", None)
                    if filler is not None:
                        add_edge(gid, filler.GlobalId)
        except Exception:
            pass
    return edges


# (ifc_class, relating_attr, related_attr) - mirrors
# backend/scripts/build_relationship_graph.py's GROUPING_REL_DEFS exactly:
# every pair of this file's elements that share the same relating object
# (same storey / same aggregation parent / same material / same
# property-set definition instance) gets an edge.
_GROUPING_REL_DEFS = [
    ("IfcRelContainedInSpatialStructure", "RelatingStructure", "RelatedElements"),
    ("IfcRelAggregates", "RelatingObject", "RelatedObjects"),
    ("IfcRelAssociatesMaterial", "RelatingMaterial", "RelatedObjects"),
    ("IfcRelDefinesByProperties", "RelatingPropertyDefinition", "RelatedObjects"),
]


def _grouping_edges(ifc_file, gid_to_element: dict) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    for ifc_class, relating_attr, related_attr in _GROUPING_REL_DEFS:
        groups: dict[int, set[str]] = {}
        try:
            rels = ifc_file.by_type(ifc_class)
        except Exception:
            continue
        for rel in rels:
            relating = getattr(rel, relating_attr, None)
            if relating is None:
                continue
            members = groups.setdefault(relating.id(), set())
            relating_gid = getattr(relating, "GlobalId", None)
            if relating_gid in gid_to_element:
                members.add(relating_gid)
            for obj in getattr(rel, related_attr, ()) or ():
                gid = getattr(obj, "GlobalId", None)
                if gid in gid_to_element:
                    members.add(gid)
        for members in groups.values():
            members = sorted(members)
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    edges.add((members[i], members[j]))
    return edges


def _spatial_knn_edges(gids: list[str], centroids: list, k: int) -> set[tuple[str, str]]:
    valid = [(g, c) for g, c in zip(gids, centroids) if c is not None]
    edges: set[tuple[str, str]] = set()
    n = len(valid)
    if n < 2:
        return edges
    k = min(k, n - 1)
    pts = np.array([c for _, c in valid])
    keys = [g for g, _ in valid]
    for i in range(n):
        dists = np.linalg.norm(pts - pts[i], axis=1)
        dists[i] = np.inf
        nearest = np.argpartition(dists, k)[:k]
        for j in nearest:
            edges.add(tuple(sorted((keys[i], keys[int(j)]))))
    return edges


# |normal_z| above this threshold (cos(45deg)) counts as a vertically-facing
# surface; below it counts as horizontally-facing - must match
# backend/scripts/backfill_fine_geometry_features.py's
# VERTICAL_NORMAL_THRESHOLD exactly, since that script is where these 3
# columns were originally derived for every row in the training parquet.
# extract_all()'s live "tabular" dict never computes them itself (only
# fine_geom_sampled_faces) - they only exist in geometry_arrays as raw
# fine_face_normals/fine_face_areas, which is fine for training (the
# parquet was backfilled once, offline) but means a fresh IFC upload
# through elclassify needs this same derivation run live, or
# build_feature_matrix's NUMERIC_COLS lookup fails outright on a missing
# column - not silently, a KeyError, for every model/input_type without
# exception (every one of them calls build_feature_matrix on this file's
# tabular rows).
_VERTICAL_NORMAL_THRESHOLD = 0.7071


def _fine_normal_features(geom_arrays: dict) -> dict:
    normals, areas = geom_arrays.get("fine_face_normals"), geom_arrays.get("fine_face_areas")
    if normals is None or areas is None or len(normals) == 0 or len(areas) == 0:
        return {"fine_normal_vertical_frac": None, "fine_normal_horizontal_frac": None, "fine_normal_planarity": None}
    normals = np.asarray(normals, dtype=np.float64)
    areas = np.asarray(areas, dtype=np.float64)
    total_area = areas.sum()
    if total_area <= 0:
        return {"fine_normal_vertical_frac": None, "fine_normal_horizontal_frac": None, "fine_normal_planarity": None}

    vertical_mask = np.abs(normals[:, 2]) > _VERTICAL_NORMAL_THRESHOLD
    weighted_sum = (normals * areas[:, None]).sum(axis=0)
    return {
        "fine_normal_vertical_frac": float((areas * vertical_mask).sum() / total_area),
        "fine_normal_horizontal_frac": float((areas * ~vertical_mask).sum() / total_area),
        "fine_normal_planarity": float(np.linalg.norm(weighted_sum) / total_area),
    }


# model name -> (torch class, .pt filename under torch_gpu/) for the two
# architectures that share input_type "mesh" (MeshFaceNet's fixed max-pool
# aggregation vs MeshGAT's learned-attention aggregation - same input shape,
# different class).
TORCH_MESH_CLASSES = {
    "MeshFaceNet": TorchMeshFaceNet,
    "MeshGAT": TorchMeshGAT,
}


@dataclass
class ElementPrediction:
    global_id: str
    ifc_class: str
    name: Optional[str]
    predicted_class: Optional[str]  # None if no usable geometry for a geometry-based model
    confidence: Optional[float]
    top3: list[tuple[str, float]]
    had_geometry: bool


@dataclass
class ClassSummary:
    model: str
    target_class: str
    matched_global_ids: list[str]
    matched_count: int
    total_count: int
    unclassified_count: int


class BuvisClassifier:
    """Loads one of the 15 ranked models and classifies every element in
    an IFC file. Model choice only changes which artifacts get loaded and
    which feature pipeline runs - the public API is identical either way."""

    def __init__(self, model_name: str, reports_dir: Optional[Path] = None):
        self.spec: ModelSpec = get_model_spec(model_name)
        self.reports_dir = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
        self.torch_reports_dir = self.reports_dir / "torch_gpu"
        self.label_encoder = make_label_encoder()
        self.class_names = [str(c) for c in self.label_encoder.classes_]
        self.device = DEVICE
        self._check_class_list_matches_training()
        self._load_artifacts()

    def _check_class_list_matches_training(self) -> None:
        """Every artifact under reports_dir was trained against whichever
        class list was live when scripts/retrain_all.py last wrote
        reports/class_names.json. If the live class list has since changed
        (classes added/deleted, not yet retrained), a stale model is
        dangerous to trust: a tabular (sklearn) model's predict_proba()
        output has no shape check against our class list at all, so a
        mismatch wouldn't crash - it would silently mislabel predictions by
        column-index offset. Fail loudly instead, before loading anything."""
        snapshot_path = self.reports_dir / "class_names.json"
        if not snapshot_path.exists():
            return  # artifacts predate this check - trust as before (no regression)
        trained_on = json.loads(snapshot_path.read_text())
        if trained_on != self.class_names:
            raise RuntimeError(
                f"Model '{self.spec.name}' in {self.reports_dir} was trained on a "
                f"different class list than the one currently configured:\n"
                f"  trained on: {trained_on}\n"
                f"  live now:   {self.class_names}\n"
                f"Run scripts/retrain_all.py (or POST /api/dataset/retrain) to "
                f"retrain against the current classes before using this model."
            )

    def _load_artifacts(self) -> None:
        spec = self.spec
        n_classes = len(self.class_names)

        if spec.input_type == "tabular":
            bundle = joblib.load(self.reports_dir / spec.artifact)
            self.model = bundle["model"]
            self.scaler = bundle["scaler"]

        elif spec.input_type == "mesh_tabular":
            shared = joblib.load(self.reports_dir / "shared_tabular_scaler.joblib")
            self.scaler = shared["scaler"]
            n_features = len(shared["feature_names"])
            self.model = TorchFusionNet(n_features, n_classes).to(self.device)
            self.model.load_state_dict(torch.load(self.torch_reports_dir / "FusionNet.pt", map_location=self.device))
            self.model.eval()

        elif spec.input_type == "mesh_tabular_mv":
            # FusionNetMV's tabular branch is identical to every other
            # model's (same 146-feature build_feature_matrix pipeline), so
            # it shares the same fitted scaler - no separate scaler was
            # ever persisted for it. shared_tabular_scaler.joblib is built
            # by training/export_shared_scaler.py; every model's own
            # StandardScaler is numerically identical anyway (same train
            # split, same columns), so this is just a conveniently-named
            # copy, not a distinct fit.
            shared = joblib.load(self.reports_dir / "shared_tabular_scaler.joblib")
            self.scaler = shared["scaler"]
            n_features = len(shared["feature_names"])
            self.model = TorchFusionNetMV(n_features, n_classes).to(self.device)
            self.model.load_state_dict(torch.load(self.torch_reports_dir / "FusionNetMV.pt", map_location=self.device))
            self.model.eval()

        elif spec.input_type == "graph_tabular":
            shared = joblib.load(self.reports_dir / "shared_tabular_scaler.joblib")
            self.scaler = shared["scaler"]
            n_features = len(shared["feature_names"])
            self.model = TorchContextGNN(n_features, n_classes).to(self.device)
            self.model.load_state_dict(torch.load(self.torch_reports_dir / "ContextGNN.pt", map_location=self.device))
            self.model.eval()

        elif spec.input_type == "stacking":
            # StackingEnsemble's 4 base models (RandomForest/LightGBM/
            # XGBoost/FusionNetMV) each carry their own fitted scaler in
            # their own .joblib, but since every one of those scalers is
            # numerically identical (see the mesh_tabular_mv branch above),
            # the shared copy is used for all 4 rather than loading and
            # discarding 3 redundant StandardScaler instances.
            shared = joblib.load(self.reports_dir / "shared_tabular_scaler.joblib")
            self.scaler = shared["scaler"]
            n_features = len(shared["feature_names"])
            self.rf_model = joblib.load(self.reports_dir / "RandomForest.joblib")["model"]
            self.lgbm_model = joblib.load(self.reports_dir / "LightGBM_tabular.joblib")["model"]
            self.xgb_model = joblib.load(self.reports_dir / "XGBoost.joblib")["model"]
            self.model = TorchFusionNetMV(n_features, n_classes).to(self.device)
            self.model.load_state_dict(torch.load(self.torch_reports_dir / "FusionNetMV.pt", map_location=self.device))
            self.model.eval()
            self.meta_learner = joblib.load(self.torch_reports_dir / "StackingEnsemble.joblib")["meta_learner"]

        elif spec.input_type == "mesh":
            torch_cls = TORCH_MESH_CLASSES[spec.name]
            self.model = torch_cls(n_classes).to(self.device)
            self.model.load_state_dict(torch.load(self.torch_reports_dir / f"{spec.name}.pt", map_location=self.device))
            self.model.eval()

        elif spec.input_type == "point":
            self.model = TorchPointEdgeNet(n_classes).to(self.device)
            self.model.load_state_dict(torch.load(self.torch_reports_dir / f"{spec.name}.pt", map_location=self.device))
            self.model.eval()

        elif spec.input_type == "mesh_knn":
            self.embed_model = TorchMetricEmbeddingNet(64).to(self.device)
            self.embed_model.load_state_dict(torch.load(self.torch_reports_dir / "MetricEmbeddingNet.pt", map_location=self.device))
            self.embed_model.eval()
            knn_bundle = joblib.load(self.torch_reports_dir / "MetricEmbeddingNet_KNN.joblib")
            self.knn = knn_bundle["knn"]

        else:
            raise ValueError(f"Unhandled input_type: {spec.input_type}")

    # ------------------------------------------------------------ public ---

    def predict_ifc(
        self, ifc_path: str, rng_seed: Optional[int] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> list[ElementPrediction]:
        """on_progress(processed, total) is called after each element's
        feature extraction - the per-element ifcopenshell geometry/property
        parsing is where almost all the wall-clock time goes, so progress
        through this loop is a good proxy for overall progress. The final
        batched model inference (fast relative to extraction, especially
        for tabular models) isn't separately tracked - progress reports up
        to ~98% through the loop, then jumps to 100% once inference and
        result assembly finish."""
        ifc_file = ifcopenshell.open(str(ifc_path))
        session = ModelSession(model_id=-1, ifc_file=ifc_file, path=str(ifc_path))
        _compute_model_context(session)

        rng = np.random.default_rng(rng_seed)
        elements = ifc_file.by_type("IfcElement")
        total = len(elements)

        global_ids: list[str] = []
        ifc_classes: list[str] = []
        names: list[Optional[str]] = []
        tabular_rows: list[dict] = []
        has_geom: list[bool] = []
        mesh_tensors: list[Optional[tuple]] = []
        point_tensors: list[Optional[np.ndarray]] = []
        mv_tensors: list[Optional[np.ndarray]] = []
        centroids: list[Optional[np.ndarray]] = []
        gid_to_element: dict[str, object] = {}

        needs_mesh = self.spec.input_type in ("mesh", "mesh_tabular", "mesh_tabular_mv", "mesh_knn", "stacking")
        needs_mv = self.spec.input_type in ("mesh_tabular_mv", "stacking")

        for i, element in enumerate(elements):
            gid = getattr(element, "GlobalId", None)
            if gid is None:
                if on_progress:
                    on_progress(i + 1, total)
                continue
            # shape comes from the session's warmed cache (built by the fast
            # multi-threaded geom.iterator in _compute_model_context above) -
            # passing it in avoids extract_all() silently recomputing every
            # element's shape a second time, single-threaded.
            extracted = extract_all(ifc_file, element, session.context, shape=session.get_shape(element))
            tabular = extracted["tabular"]
            geom_arrays = extracted["geometry_arrays"]
            tabular.update(_fine_normal_features(geom_arrays))

            global_ids.append(gid)
            ifc_classes.append(element.is_a())
            names.append(getattr(element, "Name", None))
            tabular_rows.append(tabular)
            gid_to_element[gid] = element

            verts = geom_arrays.get("verts")
            faces = geom_arrays.get("faces")
            usable = verts is not None and faces is not None and len(verts) > 0 and len(faces) > 0
            has_geom.append(usable)
            # World-space centroid (pre-normalization) for ContextGNN's
            # spatial-kNN edges - must be in a shared coordinate system
            # across elements, unlike build_mesh_tensor's per-element
            # normalized frame.
            centroids.append(np.mean(np.asarray(verts, dtype=np.float64), axis=0) if usable else None)

            if usable and needs_mesh:
                verts_n = normalize_mesh(np.asarray(verts, dtype=np.float64))
                mesh_tensors.append(build_mesh_tensor(verts_n, np.asarray(faces, dtype=np.int64), rng))
            else:
                mesh_tensors.append(None)

            if usable and self.spec.input_type == "point":
                verts_n = normalize_mesh(np.asarray(verts, dtype=np.float64))
                point_tensors.append(build_point_tensor(verts_n, np.asarray(faces, dtype=np.int64), rng))
            else:
                point_tensors.append(None)

            if usable and needs_mv:
                verts_n = normalize_mesh(np.asarray(verts, dtype=np.float64))
                mv_tensors.append(build_mv_tensor(verts_n, np.asarray(faces, dtype=np.int64), rng))
            else:
                mv_tensors.append(None)

            if on_progress:
                on_progress(i + 1, total)

        df = pd.DataFrame(tabular_rows)
        predicted_class = [None] * len(global_ids)
        confidence = [None] * len(global_ids)
        top3: list[list[tuple[str, float]]] = [[] for _ in global_ids]

        if self.spec.input_type == "tabular":
            X, _, _ = build_feature_matrix(df, fit_scaler=self.scaler)
            probs = self.model.predict_proba(X)
            self._fill_from_probs(probs, range(len(global_ids)), predicted_class, confidence, top3)

        elif self.spec.input_type == "mesh_tabular":
            idx = [i for i, t in enumerate(mesh_tensors) if t is not None]
            if idx:
                X, _, _ = build_feature_matrix(df.iloc[idx].reset_index(drop=True), fit_scaler=self.scaler)
                faces_arr = np.stack([mesh_tensors[i][0] for i in idx])
                neigh_arr = np.stack([mesh_tensors[i][1] for i in idx])
                probs = self._batched_forward(
                    len(idx), lambda s, e: self.model(
                        self._to_tensor(faces_arr[s:e]), self._to_tensor(neigh_arr[s:e], torch.long), self._to_tensor(X[s:e]),
                    ),
                )
                self._fill_from_probs(probs, idx, predicted_class, confidence, top3)

        elif self.spec.input_type == "mesh_tabular_mv":
            idx = [i for i, t in enumerate(mesh_tensors) if t is not None and mv_tensors[i] is not None]
            if idx:
                X, _, _ = build_feature_matrix(df.iloc[idx].reset_index(drop=True), fit_scaler=self.scaler)
                faces_arr = np.stack([mesh_tensors[i][0] for i in idx])
                neigh_arr = np.stack([mesh_tensors[i][1] for i in idx])
                views_arr = np.stack([mv_tensors[i] for i in idx])
                probs = self._batched_forward(
                    len(idx), lambda s, e: self.model(
                        self._to_tensor(faces_arr[s:e]), self._to_tensor(neigh_arr[s:e], torch.long),
                        self._to_tensor(X[s:e]), self._to_tensor(views_arr[s:e]),
                    ),
                )
                self._fill_from_probs(probs, idx, predicted_class, confidence, top3)

        elif self.spec.input_type == "graph_tabular":
            # Transductive - build this one file's own relationship graph
            # (6 edge sources - direct IFC connections, opening/filling
            # 2-hops, shared spatial container, shared decomposition
            # parent, shared material, shared property-set definition, plus
            # spatial k-NN - see module-level _relationship_edges/
            # _grouping_edges/_spatial_knn_edges, mirroring
            # backend/scripts/build_relationship_graph.py's training-time
            # construction exactly) and run a single whole-graph forward
            # pass over every element with a GlobalId, not just the
            # mesh-available subset - ContextGNN's node features are
            # purely tabular, so elements lacking cached mesh geometry
            # still get a real prediction here (unlike every mesh-dependent
            # input_type above).
            edges = (
                _relationship_edges(gid_to_element)
                | _grouping_edges(ifc_file, gid_to_element)
                | _spatial_knn_edges(global_ids, centroids, K_GRAPH_NEIGHBORS)
            )
            edge_index = build_edge_index(global_ids, list(edges)).to(self.device)
            X_all, _, _ = build_feature_matrix(df, fit_scaler=self.scaler)
            with torch.no_grad():
                probs = torch.softmax(self.model(self._to_tensor(X_all), edge_index), dim=1).cpu().numpy()
            self._fill_from_probs(probs, range(len(global_ids)), predicted_class, confidence, top3)

        elif self.spec.input_type == "stacking":
            # Base models are RandomForest/LightGBM/XGBoost/FusionNetMV
            # (train_stacking.py) - an element unclassifiable by FusionNetMV
            # (no usable mesh/multiview tensors) is unclassifiable here too,
            # same restriction as the mesh_tabular_mv branch above.
            idx = [i for i, t in enumerate(mesh_tensors) if t is not None and mv_tensors[i] is not None]
            if idx:
                X, _, _ = build_feature_matrix(df.iloc[idx].reset_index(drop=True), fit_scaler=self.scaler)
                rf_probs = self.rf_model.predict_proba(X)
                lgbm_probs = self.lgbm_model.predict_proba(X)
                xgb_probs = self.xgb_model.predict_proba(X)
                faces_arr = np.stack([mesh_tensors[i][0] for i in idx])
                neigh_arr = np.stack([mesh_tensors[i][1] for i in idx])
                views_arr = np.stack([mv_tensors[i] for i in idx])
                fnmv_probs = self._batched_forward(
                    len(idx), lambda s, e: self.model(
                        self._to_tensor(faces_arr[s:e]), self._to_tensor(neigh_arr[s:e], torch.long),
                        self._to_tensor(X[s:e]), self._to_tensor(views_arr[s:e]),
                    ),
                )
                # Order must match train_stacking.py's meta-feature layout
                # exactly: [RF | LightGBM | XGBoost | FusionNetMV].
                meta_X = np.concatenate([rf_probs, lgbm_probs, xgb_probs, fnmv_probs], axis=1)
                probs = self.meta_learner.predict_proba(meta_X)
                self._fill_from_probs(probs, idx, predicted_class, confidence, top3)

        elif self.spec.input_type == "mesh":
            idx = [i for i, t in enumerate(mesh_tensors) if t is not None]
            if idx:
                faces_arr = np.stack([mesh_tensors[i][0] for i in idx])
                neigh_arr = np.stack([mesh_tensors[i][1] for i in idx])
                probs = self._batched_forward(
                    len(idx), lambda s, e: self.model(self._to_tensor(faces_arr[s:e]), self._to_tensor(neigh_arr[s:e], torch.long)),
                )
                self._fill_from_probs(probs, idx, predicted_class, confidence, top3)

        elif self.spec.input_type == "point":
            idx = [i for i, t in enumerate(point_tensors) if t is not None]
            if idx:
                points_arr = np.stack([point_tensors[i] for i in idx])
                probs = self._batched_forward(len(idx), lambda s, e: self.model(self._to_tensor(points_arr[s:e])))
                self._fill_from_probs(probs, idx, predicted_class, confidence, top3)

        elif self.spec.input_type == "mesh_knn":
            idx = [i for i, t in enumerate(mesh_tensors) if t is not None]
            if idx:
                faces_arr = np.stack([mesh_tensors[i][0] for i in idx])
                neigh_arr = np.stack([mesh_tensors[i][1] for i in idx])
                emb_chunks = []
                for s in range(0, len(idx), self.BATCH_SIZE):
                    e = min(s + self.BATCH_SIZE, len(idx))
                    with torch.no_grad():
                        emb_chunks.append(self.embed_model(self._to_tensor(faces_arr[s:e]), self._to_tensor(neigh_arr[s:e], torch.long)).cpu().numpy())
                emb = np.concatenate(emb_chunks, axis=0)
                probs = self.knn.predict_proba(emb)
                full_probs = np.zeros((probs.shape[0], len(self.class_names)))
                full_probs[:, self.knn.classes_] = probs
                self._fill_from_probs(full_probs, idx, predicted_class, confidence, top3)

        return [
            ElementPrediction(
                global_id=global_ids[i], ifc_class=ifc_classes[i], name=names[i],
                predicted_class=predicted_class[i], confidence=confidence[i],
                top3=top3[i], had_geometry=has_geom[i],
            )
            for i in range(len(global_ids))
        ]

    def predict_class_summary(self, ifc_path: str, target_class: str, rng_seed: Optional[int] = None) -> ClassSummary:
        if target_class not in self.class_names:
            raise ValueError(f"Unknown class '{target_class}'. Available: {', '.join(self.class_names)}")
        preds = self.predict_ifc(ifc_path, rng_seed=rng_seed)
        matched = [p for p in preds if p.predicted_class == target_class]
        unclassified = sum(1 for p in preds if p.predicted_class is None)
        return ClassSummary(
            model=self.spec.name, target_class=target_class,
            matched_global_ids=[p.global_id for p in matched],
            matched_count=len(matched), total_count=len(preds), unclassified_count=unclassified,
        )

    # A single forward pass over every element at once blows past the
    # RTX 4080's 16GB VRAM well before 1000 elements for these architectures
    # (confirmed: a 30k-element file raised CUDA out-of-memory trying to
    # allocate one 16.65GB intermediate tensor) - training already learned
    # this lesson with its own batch_size=16; inference needs the same
    # chunking, just with a larger batch size since there's no backward
    # pass/optimizer state to also fit in memory.
    BATCH_SIZE = 64

    def _to_tensor(self, arr: np.ndarray, dtype=torch.float32) -> torch.Tensor:
        return torch.tensor(arr, dtype=dtype, device=self.device)

    def _batched_forward(self, n: int, forward_fn: Callable[[int, int], "torch.Tensor"]) -> np.ndarray:
        chunks = []
        for start in range(0, n, self.BATCH_SIZE):
            end = min(start + self.BATCH_SIZE, n)
            with torch.no_grad():
                chunks.append(torch.softmax(forward_fn(start, end), dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def _fill_from_probs(self, probs: np.ndarray, indices, predicted_class, confidence, top3) -> None:
        order = np.argsort(-probs, axis=1)
        for row, i in enumerate(indices):
            top_idx = order[row, 0]
            predicted_class[i] = self.class_names[top_idx]
            confidence[i] = float(probs[row, top_idx])
            top3[i] = [(self.class_names[j], float(probs[row, j])) for j in order[row, :3]]

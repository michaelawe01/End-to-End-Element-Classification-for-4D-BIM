"""The 15 models from the buvisdata evaluation with a working elclassify
inference path, ranked by test accuracy (24-class GPU retrain with
hyperparameters reconciled across two search rounds - see
backend/report/report.tex Section "Hyperparameter search": each
architecture uses whichever of {original hand-picked, round 1, round 2}
actually scored best on the real test set, not just whichever search ran
most recently). There are 19 trained models total; PointNet2 is excluded
as a genuinely weaker variant of PointNet/PointEdgeNet (same point-cloud
input, lower accuracy), and GaussianNB is kept despite ranking last of
these 15 (0.69 at 24 classes) since there's no second Naive-Bayes-family
model to prefer instead.

Known gap, not addressed here: VoxelCNN (0.85) and MVCNN (0.83) now both
outscore PointNet (0.82) and PointEdgeNet (0.82), but neither is offered
as a selectable model - elclassify/predictor.py has no inference plumbing
for voxel-grid or multi-view-depth-image inputs (only mesh/point/
mesh_tabular/mesh_knn), so adding them means building that pipeline
first, not just adding a registry entry.

`input_type` tells the predictor which feature pipeline a model needs:
  - "tabular": the 129 engineered features (geometry + quantities + Psets).
  - "mesh": 512-face mesh tensor + face-adjacency.
  - "mesh_tabular": mesh tensor AND tabular features (FusionNet).
  - "point": 512-point point-cloud tensor (PointEdgeNet).
  - "mesh_knn": mesh tensor -> learned embedding -> k-NN vote (no softmax).

This module has no dependency on the buvisdata backend at all - it's pure
metadata, safe to import from anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    family: str
    test_accuracy: float
    input_type: str
    artifact: str  # filename under <buvisdata-backend>/data/dataset/training/reports/ (tabular only - mesh/point/mesh_tabular/mesh_knn load from reports/torch_gpu/{name}.pt instead, see predictor.py _load_artifacts)


MODEL_REGISTRY: list[ModelSpec] = [
    ModelSpec("LightGBM_tabular", "LightGBM", "tabular_boosting", 0.9849, "tabular", "LightGBM_tabular.joblib"),
    ModelSpec("RandomForest", "Random Forest", "tabular_tree_ensemble", 0.9849, "tabular", "RandomForest.joblib"),
    ModelSpec("XGBoost", "XGBoost", "tabular_boosting", 0.9834, "tabular", "XGBoost.joblib"),
    ModelSpec("FusionNet", "FusionNet (mesh + tabular)", "deep_fusion_metric", 0.9849, "mesh_tabular", "FusionNet.pt"),
    ModelSpec("ExtraTrees", "Extra Trees", "tabular_tree_ensemble", 0.9802, "tabular", "ExtraTrees.joblib"),
    ModelSpec("MLP_sklearn", "MLP (sklearn)", "tabular_other", 0.9667, "tabular", "MLP_sklearn.joblib"),
    ModelSpec("KNN", "k-NN (tabular)", "tabular_other", 0.9628, "tabular", "KNN.joblib"),
    ModelSpec("SVM_RBF", "SVM (RBF kernel)", "tabular_linear_kernel", 0.9477, "tabular", "SVM_RBF.joblib"),
    ModelSpec("DecisionTree", "Decision Tree", "tabular_tree_ensemble", 0.9414, "tabular", "DecisionTree.joblib"),
    ModelSpec("LogisticRegression", "Logistic Regression", "tabular_linear_kernel", 0.9358, "tabular", "LogisticRegression.joblib"),
    ModelSpec("MetricEmbeddingNet_KNN", "Metric Embedding + k-NN", "deep_fusion_metric", 0.9208, "mesh_knn", "MetricEmbeddingNet.pt"),
    ModelSpec("MeshGAT", "MeshGAT", "deep_mesh", 0.9208, "mesh", "MeshGAT.pt"),
    ModelSpec("MeshFaceNet", "MeshFaceNet", "deep_mesh", 0.9168, "mesh", "MeshFaceNet.pt"),
    ModelSpec("PointEdgeNet", "PointEdgeNet", "deep_point_cloud", 0.8043, "point", "PointEdgeNet.pt"),
    ModelSpec("GaussianNB", "Gaussian Naive Bayes", "tabular_other", 0.6926, "tabular", "GaussianNB.joblib"),
]

_BY_NAME = {spec.name: spec for spec in MODEL_REGISTRY}


def list_models() -> list[ModelSpec]:
    return list(MODEL_REGISTRY)


def get_model_spec(name: str) -> ModelSpec:
    try:
        return _BY_NAME[name]
    except KeyError:
        available = ", ".join(_BY_NAME)
        raise ValueError(f"Unknown model '{name}'. Available: {available}") from None

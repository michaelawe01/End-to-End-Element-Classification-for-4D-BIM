"""The 15 strongest models from the buvisdata evaluation, ranked by test
accuracy - the pool this package lets a caller choose from (there are 19
trained models total; VoxelCNN/MVCNN/PointNet/PointNet2 are excluded here
since they finished below PointEdgeNet and would just pad the list without
adding a genuinely different, worthwhile choice).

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
    artifact: str  # filename under <buvisdata-backend>/data/dataset/training/reports/


MODEL_REGISTRY: list[ModelSpec] = [
    ModelSpec("LogisticRegression", "Logistic Regression", "tabular_linear_kernel", 1.0000, "tabular", "LogisticRegression.joblib"),
    ModelSpec("SVM_RBF", "SVM (RBF kernel)", "tabular_linear_kernel", 1.0000, "tabular", "SVM_RBF.joblib"),
    ModelSpec("FusionNet", "FusionNet (mesh + tabular)", "deep_fusion_metric", 1.0000, "mesh_tabular", "FusionNet.keras"),
    ModelSpec("ExtraTrees", "Extra Trees", "tabular_tree_ensemble", 0.9954, "tabular", "ExtraTrees.joblib"),
    ModelSpec("KNN", "k-NN (tabular)", "tabular_other", 0.9954, "tabular", "KNN.joblib"),
    ModelSpec("RandomForest", "Random Forest", "tabular_tree_ensemble", 0.9907, "tabular", "RandomForest.joblib"),
    ModelSpec("MLP_sklearn", "MLP (sklearn)", "tabular_other", 0.9815, "tabular", "MLP_sklearn.joblib"),
    ModelSpec("XGBoost", "XGBoost", "tabular_boosting", 0.9769, "tabular", "XGBoost.joblib"),
    ModelSpec("LightGBM_tabular", "LightGBM", "tabular_boosting", 0.9722, "tabular", "LightGBM_tabular.joblib"),
    ModelSpec("DecisionTree", "Decision Tree", "tabular_tree_ensemble", 0.9722, "tabular", "DecisionTree.joblib"),
    ModelSpec("GaussianNB", "Gaussian Naive Bayes", "tabular_other", 0.9491, "tabular", "GaussianNB.joblib"),
    ModelSpec("MetricEmbeddingNet_KNN", "Metric Embedding + k-NN", "deep_fusion_metric", 0.9491, "mesh_knn", "MetricEmbeddingNet.keras"),
    ModelSpec("MeshFaceNet", "MeshFaceNet", "deep_mesh", 0.9398, "mesh", "MeshFaceNet.keras"),
    ModelSpec("MeshGAT", "MeshGAT", "deep_mesh", 0.9259, "mesh", "MeshGAT.keras"),
    ModelSpec("PointEdgeNet", "PointEdgeNet", "deep_point_cloud", 0.9120, "point", "PointEdgeNet.keras"),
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

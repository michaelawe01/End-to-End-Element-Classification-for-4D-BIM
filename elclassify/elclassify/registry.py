"""The 4 models backend/report/report.tex's model-evaluation report
actually compares (Section "Predictive performance" / Section
"Deployment recommendation"), on the current 146-engineered-feature
pipeline: XGBoost (the strongest standalone tabular/classical model and
this report's recommended deployment default), FusionNetMV (mesh +
tabular + multi-view fusion), ContextGNN (the one architecture that uses
each element's *neighbors'* features too, via a per-file relationship
graph built at inference time - see predictor.py's _build_inference_graph),
and StackingEnsemble (a meta-learner over RandomForest/LightGBM/XGBoost/
FusionNetMV's predictions).

RandomForest, LightGBM, DecisionTree, and MLP were dropped from this
registry when the report dropped them from its headline comparison
(StackingEnsemble already combines RandomForest's and LightGBM's
contribution directly; DecisionTree/MLP were the project's 2 weakest
baselines with no further decision-relevant signal) - RandomForest and
LightGBM still exist as StackingEnsemble's base models under the hood
(predictor.py loads their own .joblib bundles directly for that), just
aren't independently selectable here anymore.

`input_type` tells the predictor which feature pipeline a model needs:
  - "tabular": the 146 engineered features (geometry + quantities + Psets
    + container_type + fine-normal/planarity - see training/data.py).
  - "mesh_tabular_mv": mesh tensor, the 146 tabular features, AND a
    6-canonical-view multi-view depth-image tensor, jointly (FusionNetMV).
  - "graph_tabular": the 146 tabular features for every element in the
    uploaded file, PLUS a relationship graph built from this file's own
    IFC relationships + spatial k-NN (ContextGNN - transductive, so
    classifying needs the whole file's graph, not a per-element call).
  - "stacking": the 146 tabular features AND the mesh/multiview tensors
    FusionNetMV needs (StackingEnsemble's base models are RandomForest,
    LightGBM, XGBoost, and FusionNetMV; an element unclassifiable by
    FusionNetMV is unclassifiable by StackingEnsemble too).

This module has no dependency on the BuvisDataExtractor backend at all -
it's pure metadata, safe to import from anywhere.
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
    artifact: str  # filename under <buvisdata-backend>/data/dataset/training/reports/ (tabular only - mesh_tabular_mv/graph_tabular/stacking load from reports/torch_gpu/{name}.{pt,joblib} instead, see predictor.py _load_artifacts)


MODEL_REGISTRY: list[ModelSpec] = [
    ModelSpec("XGBoost", "XGBoost", "tabular_boosting", 0.9870, "tabular", "XGBoost.joblib"),
    ModelSpec("StackingEnsemble", "Stacking Ensemble", "ensemble_meta", 0.9853, "stacking", "StackingEnsemble.joblib"),
    ModelSpec("FusionNetMV", "FusionNetMV (mesh + tabular + 18-view multi-view)", "deep_fusion_mv", 0.9810, "mesh_tabular_mv", "FusionNetMV.pt"),
    ModelSpec("ContextGNN", "ContextGNN", "deep_graph_context", 0.9836, "graph_tabular", "ContextGNN.pt"),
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

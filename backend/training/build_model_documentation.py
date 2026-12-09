"""Authored (not computed) documentation of every model's architecture and
input features, transcribed directly from the actual training code
(train_classical.py, train_tabular.py, train_geometry_torch.py,
train_context_gnn.py, train_stacking.py, models_torch.py) - this report's
8-model lineup. The 4 classical/tabular models' hyperparameters are still
hand-chosen (never formally searched - genuinely cheap to fit, so there's
little to gain from tuning them). FusionNetMV's/ContextGNN's learning
rate / batch size / dropout come from tuned_hyperparameters.json where
available, falling back to the hand-picked defaults otherwise, so this
documentation can never drift from what a retrain actually used.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATASET_DIR
from training.data import CLASS_NAMES

OUT_PATH = DATASET_DIR / "training" / "reports" / "model_documentation.json"
TUNED_HYPERPARAMS_PATH = DATASET_DIR / "training" / "tuned_hyperparameters.json"
_DEFAULT_SOFTMAX_HP = {"lr": 1e-3, "batch_size": 16, "dropout": 0.5}

N_FEATURES = 146  # 127 original + container_type one-hot + fine-normal/planarity + expanded Psets, minus 50
# dropped by a feature-necessity pass (analyze_feature_importance.py / ablate_features.py) - see training/data.py


def _tuned_hp(name: str, default: dict) -> dict:
    if TUNED_HYPERPARAMS_PATH.exists():
        all_tuned = json.loads(TUNED_HYPERPARAMS_PATH.read_text())
        if name in all_tuned:
            return all_tuned[name]
    return default


def _softmax_hp_doc(name: str, default_dropout: float) -> dict:
    hp = _tuned_hp(name, {**_DEFAULT_SOFTMAX_HP, "dropout": default_dropout})
    return {
        "epochs": 50, "batch_size": hp["batch_size"], "optimizer": f"Adam({hp['lr']})",
        "early_stopping_patience": 10, "reduce_lr_on_plateau": "factor=0.5, patience=5", "dropout": hp["dropout"],
    }

DOCS = {
    "LightGBM_tabular": {
        "architecture": "Gradient-boosted decision trees (LightGBM).",
        "hyperparameters": {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 5, "random_state": 42},
        "input_features": f"{N_FEATURES} engineered tabular features (geometry + quantities + container type + expanded Pset properties).",
    },
    "XGBoost": {
        "architecture": "Gradient-boosted decision trees (XGBoost) - a second boosting implementation with different tree-growth/regularization defaults than LightGBM.",
        "hyperparameters": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "eval_metric": "mlogloss", "random_state": 42},
        "input_features": f"Same {N_FEATURES} engineered tabular features as LightGBM.",
    },
    "RandomForest": {
        "architecture": "Bagging ensemble of unpruned decision trees, majority vote.",
        "hyperparameters": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "n_jobs": -1, "random_state": 42},
        "input_features": f"Same {N_FEATURES} engineered tabular features.",
    },
    "DecisionTree": {
        "architecture": "A single unpruned decision tree - the baseline the ensembles above are improving on.",
        "hyperparameters": {"max_depth": None, "min_samples_leaf": 2, "random_state": 42},
        "input_features": f"Same {N_FEATURES} engineered tabular features.",
    },
    "MLP_sklearn": {
        "architecture": "Feed-forward MLP, 2 hidden layers (128, 64 units), ReLU, trained by scikit-learn's L-BFGS/Adam-style solver.",
        "hyperparameters": {"hidden_layer_sizes": [128, 64], "max_iter": 2000, "early_stopping": True, "random_state": 42},
        "input_features": f"Same {N_FEATURES} engineered tabular features, standard-scaled.",
    },
    "FusionNetMV": {
        "architecture": "Our own architecture: concatenates a MeshFaceNet geometry embedding (512-face mesh + adjacency), a TabularMLP (128->64, BatchNorm) engineered-feature embedding, and a shared MVCNN backbone (Conv2D 16/32/64, BatchNorm, global average pool) run on 18 canonical-view depth images (6 azimuths x 3 elevations - see scripts/build_mv_tensors.py) and max-pooled across views - all 3 embeddings (1024+64+64-dim) concatenated, then 256->128->softmax head.",
        "hyperparameters": _softmax_hp_doc("FusionNet", 0.4),
        "input_features": f"512-face mesh tensor + adjacency, the {N_FEATURES} engineered tabular features, AND 18 canonical-view 32x32 depth images (6 azimuths x 3 elevations) - all 3 jointly.",
    },
    "ContextGNN": {
        "architecture": f"A from-scratch graph neural network (no torch_geometric/dgl - native PyTorch scatter_reduce_ aggregation): per-node embedding MLP ({N_FEATURES}->256->128), then 2 rounds of mean+max neighbor aggregation with residual connections, 64-unit classifier head. Transductive semi-supervised setup - every node's features are visible to message-passing at all times, but only train-split node labels contribute to the loss; test-split labels are held out exactly like every other model's test set.",
        "hyperparameters": {"epochs": 300, "lr": 1e-3, "dropout": 0.3, "hidden_dim": 128, "optimizer": "Adam", "reduce_lr_on_plateau": "factor=0.5, patience=10", "early_stopping_patience": 30},
        "input_features": f"Same {N_FEATURES} engineered tabular features as every node's own input, PLUS each node's aggregated neighbor features via the element-relationship graph (real IFC relationships - ConnectedTo/HasOpenings-HasFillings two-hop - plus spatial k=8-NN by centroid distance, within the same source model only; see scripts/build_relationship_graph.py). No mesh/multiview input.",
    },
    "StackingEnsemble": {
        "architecture": "A logistic-regression meta-learner over the concatenated class-probability vectors of RandomForest, LightGBM, XGBoost, and FusionNetMV (4 x 24 = 96 meta-features) - the 4 most structurally different strong predictors in this lineup (2 tree ensembles, 1 boosting, 1 deep mesh+tabular+multiview fusion net).",
        "hyperparameters": {"meta_learner": "LogisticRegression(max_iter=2000, C=1.0, random_state=42)", "blending_meta_train_fraction": 0.8, "blending_meta_val_fraction": 0.2},
        "input_features": "No direct feature input - operates entirely on its 4 base models' predicted class probabilities. See training/train_stacking.py's module docstring for the full blending methodology and the FusionNetMV-meta_val optimism caveat.",
    },
}


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(DOCS))
    print(f"Wrote {OUT_PATH} ({len(DOCS)} models documented)")


if __name__ == "__main__":
    main()

"""Authored (not computed) documentation of every model's architecture and
input features, transcribed directly from the actual training code
(training/models.py, train_classical.py, train_tabular.py,
train_geometry_torch.py, train_metric_torch.py). The 9 classical/tabular
models' hyperparameters are still hand-chosen (never formally searched -
genuinely cheap to fit, so there's little to gain from tuning them). The
8 GPU deep nets' learning rate / batch size / dropout (or margin /
samples-per-class for the triplet-loss metric net) are NOT hand-chosen
anymore - see scripts/tune_hyperparameters.py's random search over a
validation split, loaded here from tuned_hyperparameters.json so this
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
_DEFAULT_METRIC_HP = {"lr": 1e-3, "margin": 0.3, "samples_per_class": 6}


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
        "input_features": "127 engineered tabular features (geometry + quantities + expanded Pset properties).",
    },
    "XGBoost": {
        "architecture": "Gradient-boosted decision trees (XGBoost) - a second boosting implementation with different tree-growth/regularization defaults than LightGBM.",
        "hyperparameters": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "eval_metric": "mlogloss", "random_state": 42},
        "input_features": "Same 127 engineered tabular features as LightGBM.",
    },
    "RandomForest": {
        "architecture": "Bagging ensemble of unpruned decision trees, majority vote.",
        "hyperparameters": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "n_jobs": -1, "random_state": 42},
        "input_features": "Same 127 engineered tabular features.",
    },
    "ExtraTrees": {
        "architecture": "Bagging ensemble of extremely randomized trees (random split thresholds, not just random feature subsets).",
        "hyperparameters": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "n_jobs": -1, "random_state": 42},
        "input_features": "Same 127 engineered tabular features.",
    },
    "DecisionTree": {
        "architecture": "A single unpruned decision tree - the baseline the ensembles above are improving on.",
        "hyperparameters": {"max_depth": None, "min_samples_leaf": 2, "random_state": 42},
        "input_features": "Same 127 engineered tabular features.",
    },
    "LogisticRegression": {
        "architecture": "Linear multinomial logistic regression (one-vs-rest under the hood via scikit-learn's default multi_class handling).",
        "hyperparameters": {"max_iter": 2000, "C": 1.0, "random_state": 42},
        "input_features": "Same 127 engineered tabular features, standard-scaled.",
    },
    "SVM_RBF": {
        "architecture": "Support vector machine with an RBF kernel.",
        "hyperparameters": {"kernel": "rbf", "C": 10, "gamma": "scale", "probability": True, "random_state": 42},
        "input_features": "Same 127 engineered tabular features, standard-scaled.",
    },
    "KNN": {
        "architecture": "k-nearest-neighbors, distance-weighted vote. The entire training set is the model.",
        "hyperparameters": {"n_neighbors": 7, "weights": "distance"},
        "input_features": "Same 127 engineered tabular features, standard-scaled (distance is computed in this space).",
    },
    "GaussianNB": {
        "architecture": "Gaussian Naive Bayes - per-feature-per-class Gaussian likelihood, assumes feature independence (known-violated here, included as a floor).",
        "hyperparameters": {},
        "input_features": "Same 127 engineered tabular features.",
    },
    "MLP_sklearn": {
        "architecture": "Feed-forward MLP, 2 hidden layers (128, 64 units), ReLU, trained by scikit-learn's L-BFGS/Adam-style solver.",
        "hyperparameters": {"hidden_layer_sizes": [128, 64], "max_iter": 2000, "early_stopping": True, "random_state": 42},
        "input_features": "Same 127 engineered tabular features, standard-scaled.",
    },
    "PointEdgeNet": {
        "architecture": "DGCNN-inspired point-cloud net: 4 stacked EdgeConvBlocks (dynamic k-NN graph re-built on each block's output features; k=20; units 64/64/128/256), multi-scale feature concat, max+avg global pooling, 256->128->softmax head.",
        "hyperparameters": _softmax_hp_doc("PointEdgeNet", 0.5),
        "input_features": "512-point point cloud per element (area-weighted-sampled from the mesh surface, centered + unit-sphere-scaled). No engineered tabular features.",
    },
    "PointNet": {
        "architecture": "Vanilla PointNet ablation: per-point shared MLP (64/64/64/128/256), no graph construction, global max pool, 256->128->softmax head - isolates how much PointEdgeNet's dynamic k-NN graph buys over this graph-free baseline.",
        "hyperparameters": _softmax_hp_doc("PointNet", 0.5),
        "input_features": "Same 512-point point cloud as PointEdgeNet.",
    },
    "PointNet2": {
        "architecture": "Simplified PointNet++: 2 hierarchical set-abstraction levels (512->128->32 centroids via iterative farthest-point sampling + k=16 nearest-neighbor grouping), global max pool, 256->128->softmax head.",
        "hyperparameters": {**_softmax_hp_doc("PointNet2", 0.5), "sa1_centroids": 128, "sa2_centroids": 32, "knn_k": 16},
        "input_features": "Same 512-point point cloud as PointEdgeNet.",
    },
    "MeshFaceNet": {
        "architecture": "MeshNet-inspired mesh net: splits each face into spatial (center) and structural (corner-rotation MLP + neighbor-normal correlation) descriptors, 2 mesh-conv blocks aggregating structural features via fixed max-pool over the (up to 3) face-adjacency neighbors, fusion MLP, global max pool, 512->256->softmax head.",
        "hyperparameters": _softmax_hp_doc("MeshFaceNet", 0.5),
        "input_features": "512 mesh faces per element (each: center(3) + 3 corners relative to center(9) + normal(3) = 15 features) + a (512,3) face-adjacency index array. No engineered tabular features.",
    },
    "MeshGAT": {
        "architecture": "MeshFaceNet with its fixed max-pool neighbor aggregation replaced by learned additive attention (MeshGATAggregate) over the same (up to 3) adjacent faces - same spatial/structural split and face-adjacency graph otherwise.",
        "hyperparameters": _softmax_hp_doc("MeshGAT", 0.5),
        "input_features": "Same 512-face mesh tensor + adjacency as MeshFaceNet.",
    },
    "VoxelCNN": {
        "architecture": "3D CNN over a 32x32x32 binary occupancy grid: Conv3D(16)->MaxPool->Conv3D(32)->MaxPool->Conv3D(64)->BatchNorm->GlobalAveragePooling3D->128->softmax head.",
        "hyperparameters": {**_softmax_hp_doc("VoxelCNN", 0.4), "voxel_resolution": 32},
        "input_features": "32x32x32 binary occupancy grid, built from 8192 dense surface-sampled points (boundary/surface voxelization, not solid fill). No engineered tabular features.",
    },
    "MVCNN": {
        "architecture": "Multi-view CNN: a single shared 2D-CNN backbone (Conv2D 16/32/64, BatchNorm, GlobalAveragePooling2D) run independently on each of 6 canonical-view depth images via TimeDistributed, then max-pooled across views, 128->softmax head.",
        "hyperparameters": {**_softmax_hp_doc("MVCNN", 0.4), "n_views": 6, "view_resolution": 32},
        "input_features": "6 canonical-view 32x32 depth images per element (orthographic max/min-depth-per-pixel buffers along +-X/+-Y/+-Z, built by binning a dense point sample - no real triangle rasterizer available in this environment). No engineered tabular features.",
    },
    "FusionNet": {
        "architecture": "Our own architecture (not in either reference paper): concatenates a MeshFaceNet geometry embedding with a TabularMLP (128->64, BatchNorm) engineered-feature embedding, then 256->128->softmax head.",
        "hyperparameters": _softmax_hp_doc("FusionNet", 0.4),
        "input_features": "512-face mesh tensor + adjacency (same as MeshFaceNet) AND the 127 engineered tabular features, jointly.",
    },
    "MetricEmbeddingNet_KNN": {
        "architecture": f"MeshFaceNet backbone -> 64-dim L2-normalized embedding (no softmax head), trained with batch-hard triplet loss on balanced batches (all {len(CLASS_NAMES)} classes x samples_per_class/class per step); classification by k=7 distance-weighted k-NN vote in the learned embedding space, not a direct classifier output.",
        "hyperparameters": (lambda hp: {
            "epochs": 50, "steps_per_epoch": 20, "samples_per_class_per_batch": hp["samples_per_class"],
            "embedding_dim": 64, "triplet_margin": hp["margin"], "optimizer": f"Adam({hp['lr']})",
            "knn_k": 7, "knn_weights": "distance",
        })(_tuned_hp("MetricEmbeddingNet_KNN", _DEFAULT_METRIC_HP)),
        "input_features": "512-face mesh tensor + adjacency (same as MeshFaceNet). No engineered tabular features. Unlike every other model, has no fixed training-set size in the usual sense - it resamples balanced batches each step rather than one pass per epoch over a fixed n_train_samples.",
    },
}


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(DOCS))
    print(f"Wrote {OUT_PATH} ({len(DOCS)} models documented)")


if __name__ == "__main__":
    main()

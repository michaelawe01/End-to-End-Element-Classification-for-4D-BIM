"""Data-driven hyperparameter search for the GPU-trained deep nets
(training/train_geometry_torch.py, train_metric_torch.py) - replaces the
hand-picked, one-size-fits-all defaults (lr=1e-3, batch_size=16,
dropout=0.5 for every architecture) those scripts used before, now that
GPU training is cheap enough to afford an actual search instead of a
single guess per architecture.

Carves TWO validation splits OUT OF THE TRAINING DATA ONLY (15% each,
stratified by label, different random seeds) for every architecture - the
held-out test set in test.npz/test_voxel.npz/test_mv.npz is never touched
during the search, so the chosen hyperparameters aren't fit to the
numbers this project reports as "test accuracy" (that would invalidate
the test set's whole purpose). Scoring each trial by its MEAN accuracy
across both splits, not one, matters in practice: a single validation
split let VoxelCNN's first search pick a configuration that then
regressed on the real test set (see backend/report/report.tex's
"Hyperparameter search" section) - averaging two splits is a direct,
cheap hedge against exactly that kind of split-specific noise ("did this
config actually generalize, or just get lucky with which rows landed in
validation").

Random search, not exhaustive grid: N_TRIALS random draws from each
architecture's search space (learning rate x batch size x dropout for the
7 softmax nets; learning rate x margin x samples-per-class for the
triplet-loss metric net), each trained for a reduced epoch budget
(TUNE_EPOCHS, with a tighter early-stopping patience than the full run)
and scored by mean validation accuracy across both splits. The winning
combination per architecture is written to
data/dataset/training/tuned_hyperparameters.json, which
train_geometry_torch.py / train_metric_torch.py read automatically on
their next run (falling back to the old hand-picked defaults if this
file doesn't exist).

Run this once before scripts/retrain_all.py (or re-run it whenever the
labeled dataset changes enough that the old search's winners might no
longer be optimal) - retrain_all.py itself does not run this
automatically, since a search is a separate, deliberate decision from a
routine retrain on the same hyperparameters.
"""
import json
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.models_torch import (
    FusionNet, MeshFaceNet, MeshGAT, MVCNN, PointEdgeNet, PointNet, PointNet2, VoxelCNN,
)
from training.train_geometry_torch import _train_core, DEVICE
from training.train_metric_torch import train_metric_core, embed_knn_eval

TRAINING_DIR = DATASET_DIR / "training"
TENSOR_DIR = TRAINING_DIR / "tensors"
OUT_PATH = TRAINING_DIR / "tuned_hyperparameters.json"

VAL_FRACTION = 0.15
VAL_SEEDS = [0, 1]  # two different validation splits, averaged per trial
SEED = 0

N_TRIALS = 8
TUNE_EPOCHS = 15
TUNE_PATIENCE = 5

# Round 2: the first search (lr in [5e-4, 2e-3], batch in [16, 32]) found
# every architecture wanting the smallest lr and largest batch in that
# grid - a sign the true optimum might lie further in that direction, not
# evidence 5e-4/32 was actually the best available. This round extends
# both ranges to check.
LR_CHOICES = [1e-4, 2e-4, 5e-4, 1e-3]
BATCH_CHOICES = [32, 64, 128]
DROPOUT_CHOICES = [0.2, 0.3, 0.5]

# MetricEmbeddingNet's own hyperparameter surface (triplet loss - no
# dropout, no minibatch size in the usual sense).
METRIC_LR_CHOICES = [1e-4, 2e-4, 5e-4, 1e-3]
METRIC_MARGIN_CHOICES = [0.2, 0.3, 0.5]
METRIC_SAMPLES_CHOICES = [4, 6, 8]


def sample_trials(choices_by_param: dict, n_trials: int, rng: np.random.Generator) -> list[dict]:
    """n_trials random draws (without replacement if the grid is small
    enough) from the cartesian product of choices_by_param."""
    grid = [dict(zip(choices_by_param.keys(), combo)) for combo in product(*choices_by_param.values())]
    idx = rng.choice(len(grid), size=min(n_trials, len(grid)), replace=False)
    return [grid[i] for i in idx]


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["points"], d["faces"], d["neighbors"], d["labels"], d["keys"]


def load_voxel_split(name):
    d = np.load(TENSOR_DIR / f"{name}_voxel.npz", allow_pickle=True)
    return d["voxels"], d["labels"], d["keys"]


def load_mv_split(name):
    d = np.load(TENSOR_DIR / f"{name}_mv.npz", allow_pickle=True)
    return d["views"], d["labels"], d["keys"]


def carve_val(n: int, y: np.ndarray, rng_seed: int) -> tuple:
    """Returns (train_idx, val_idx), stratified by label."""
    idx = np.arange(n)
    train_idx, val_idx = train_test_split(idx, test_size=VAL_FRACTION, random_state=rng_seed, stratify=y)
    return train_idx, val_idx


def tune_softmax_arch(name: str, model_cls, tensors_tr: tuple, y_tr: np.ndarray, n_classes: int,
                       extra_ctor_args: tuple = (), rng: np.random.Generator = None) -> dict:
    splits = [carve_val(len(y_tr), y_tr, seed) for seed in VAL_SEEDS]
    trials = sample_trials({"lr": LR_CHOICES, "batch_size": BATCH_CHOICES, "dropout": DROPOUT_CHOICES}, N_TRIALS, rng)
    print(f"\n=== tuning {name} ({len(trials)} trials x {len(splits)} val splits, {TUNE_EPOCHS} epochs each) ===")

    best_hp, best_mean_val_acc = None, -1.0
    for i, hp in enumerate(trials):
        t0 = time.perf_counter()
        split_accs = []
        for train_idx, val_idx in splits:
            sub_train_tensors = tuple(t[train_idx] for t in tensors_tr)
            sub_val_tensors = tuple(t[val_idx] for t in tensors_tr)
            y_sub_train, y_val = y_tr[train_idx], y_tr[val_idx]
            model = model_cls(*extra_ctor_args, n_classes, dropout=hp["dropout"])
            _, val_acc, _, _, _, _ = _train_core(
                model, sub_train_tensors, y_sub_train, sub_val_tensors, y_val,
                epochs=TUNE_EPOCHS, batch_size=hp["batch_size"], lr=hp["lr"], patience=TUNE_PATIENCE,
            )
            split_accs.append(val_acc)
        mean_val_acc = float(np.mean(split_accs))
        elapsed = time.perf_counter() - t0
        print(f"  trial {i+1}/{len(trials)}  {hp}  val_acc={split_accs}  mean={mean_val_acc:.4f}  ({elapsed:.1f}s)")
        if mean_val_acc > best_mean_val_acc:
            best_mean_val_acc, best_hp = mean_val_acc, hp

    print(f"  -> best: {best_hp}  mean val_acc={best_mean_val_acc:.4f}")
    return best_hp


def tune_metric(faces_tr, neigh_tr, y_tr, n_classes, rng: np.random.Generator) -> dict:
    splits = [carve_val(len(y_tr), y_tr, seed) for seed in VAL_SEEDS]
    trials = sample_trials(
        {"lr": METRIC_LR_CHOICES, "margin": METRIC_MARGIN_CHOICES, "samples_per_class": METRIC_SAMPLES_CHOICES},
        N_TRIALS, rng,
    )
    print(f"\n=== tuning MetricEmbeddingNet_KNN ({len(trials)} trials x {len(splits)} val splits, {TUNE_EPOCHS} epochs each) ===")

    best_hp, best_mean_val_acc = None, -1.0
    for i, hp in enumerate(trials):
        t0 = time.perf_counter()
        split_accs = []
        for train_idx, val_idx in splits:
            sub_faces_tr, sub_neigh_tr, y_sub_train = faces_tr[train_idx], neigh_tr[train_idx], y_tr[train_idx]
            sub_faces_val, sub_neigh_val, y_val = faces_tr[val_idx], neigh_tr[val_idx], y_tr[val_idx]
            model, _, _, _, _ = train_metric_core(
                sub_faces_tr, sub_neigh_tr, y_sub_train, n_classes,
                lr=hp["lr"], margin=hp["margin"], samples_per_class=hp["samples_per_class"], epochs=TUNE_EPOCHS,
            )
            val_acc, _, _ = embed_knn_eval(model, sub_faces_tr, sub_neigh_tr, y_sub_train, sub_faces_val, sub_neigh_val, y_val)
            split_accs.append(val_acc)
        mean_val_acc = float(np.mean(split_accs))
        elapsed = time.perf_counter() - t0
        print(f"  trial {i+1}/{len(trials)}  {hp}  val_acc={split_accs}  mean={mean_val_acc:.4f}  ({elapsed:.1f}s)")
        if mean_val_acc > best_mean_val_acc:
            best_mean_val_acc, best_hp = mean_val_acc, hp

    print(f"  -> best: {best_hp}  mean val_acc={best_mean_val_acc:.4f}")
    return best_hp


def main():
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    rng = np.random.default_rng(SEED)
    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    points_tr, faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    y_train = le.transform(labels_tr)

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    points_tr_t = to_t(points_tr)
    faces_tr_t, neigh_tr_t = to_t(faces_tr), to_t(neigh_tr, torch.long)

    results = {}

    results["PointEdgeNet"] = tune_softmax_arch("PointEdgeNet", PointEdgeNet, (points_tr_t,), y_train, n_classes, rng=rng)
    results["PointNet"] = tune_softmax_arch("PointNet", PointNet, (points_tr_t,), y_train, n_classes, rng=rng)
    results["PointNet2"] = tune_softmax_arch("PointNet2", PointNet2, (points_tr_t,), y_train, n_classes, rng=rng)
    results["MeshFaceNet"] = tune_softmax_arch("MeshFaceNet", MeshFaceNet, (faces_tr_t, neigh_tr_t), y_train, n_classes, rng=rng)
    results["MeshGAT"] = tune_softmax_arch("MeshGAT", MeshGAT, (faces_tr_t, neigh_tr_t), y_train, n_classes, rng=rng)

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet").set_index("key")
    tab_train_df = df.loc[keys_tr].reset_index()
    X_train, _, _ = build_feature_matrix(tab_train_df)
    X_train_t = to_t(X_train)
    results["FusionNet"] = tune_softmax_arch(
        "FusionNet", FusionNet, (faces_tr_t, neigh_tr_t, X_train_t), y_train, n_classes,
        extra_ctor_args=(X_train.shape[1],), rng=rng,
    )

    voxels_tr, vlabels_tr, _ = load_voxel_split("train")
    vy_train = le.transform(vlabels_tr)
    results["VoxelCNN"] = tune_softmax_arch("VoxelCNN", VoxelCNN, (to_t(voxels_tr),), vy_train, n_classes, rng=rng)

    views_tr, mlabels_tr, _ = load_mv_split("train")
    my_train = le.transform(mlabels_tr)
    results["MVCNN"] = tune_softmax_arch("MVCNN", MVCNN, (to_t(views_tr),), my_train, n_classes, rng=rng)

    results["MetricEmbeddingNet_KNN"] = tune_metric(faces_tr, neigh_tr, y_train, n_classes, rng)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWrote tuned hyperparameters -> {OUT_PATH}")
    for name, hp in results.items():
        print(f"  {name}: {hp}")


if __name__ == "__main__":
    main()

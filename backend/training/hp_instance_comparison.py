"""Hyperparameter-search-instance comparison for the report's 5 in-scope
deep nets (MeshGAT, MeshFaceNet, MVCNN, FusionNet, MetricEmbeddingNet+kNN -
the other 4 original deep nets aren't shipped in the app, see report.tex's
intro). Trains each model fresh under 3 fixed hyperparameter instances and
records held-out test accuracy for each, for a table + line graph showing
which instance each model actually prefers.

Deliberately side-effect-free: uses the same _train_core / train_metric_core
functions the real training scripts call, but never writes to
reports/torch_gpu/ - this is a comparison experiment, not a retrain, and
must not touch the checkpoints the live app serves. A reduced epoch budget
(TUNE_EPOCHS, matching scripts/tune_hyperparameters.py's own convention)
keeps 5 models x 3 instances tractable on this GPU.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.models_torch import FusionNet, MeshFaceNet, MeshGAT, MVCNN
from training.train_geometry_torch import _train_core, DEVICE
from training.train_metric_torch import train_metric_core, embed_knn_eval

TRAINING_DIR = DATASET_DIR / "training"
TENSOR_DIR = TRAINING_DIR / "tensors"
REPORTS_DIR = TRAINING_DIR / "reports"
OUT_PATH = REPORTS_DIR / "hp_instance_comparison.json"

TUNE_EPOCHS = 15
TUNE_PATIENCE = 5

# 3 fixed instances spanning scripts/tune_hyperparameters.py's own search
# ranges (LR_CHOICES/BATCH_CHOICES/DROPOUT_CHOICES) - not re-running that
# random search, just picking 3 representative points across it directly.
INSTANCES = [
    {"name": "Instance 1 (low lr, small batch)", "lr": 1e-4, "batch_size": 32, "dropout": 0.3},
    {"name": "Instance 2 (mid lr, small batch)", "lr": 5e-4, "batch_size": 32, "dropout": 0.3},
    {"name": "Instance 3 (high lr, large batch)", "lr": 1e-3, "batch_size": 64, "dropout": 0.2},
]
METRIC_INSTANCES = [
    {"name": "Instance 1 (low lr, small margin)", "lr": 1e-4, "margin": 0.2, "samples_per_class": 4},
    {"name": "Instance 2 (mid lr, mid margin)", "lr": 5e-4, "margin": 0.3, "samples_per_class": 6},
    {"name": "Instance 3 (high lr, large margin)", "lr": 1e-3, "margin": 0.5, "samples_per_class": 8},
]


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["points"], d["faces"], d["neighbors"], d["labels"], d["keys"]


def load_mv_split(name):
    d = np.load(TENSOR_DIR / f"{name}_mv.npz", allow_pickle=True)
    return d["views"], d["labels"], d["keys"]


def main():
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    _, faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    _, faces_te, neigh_te, labels_te, _ = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    faces_tr_t, neigh_tr_t = to_t(faces_tr), to_t(neigh_tr, torch.long)
    faces_te_t, neigh_te_t = to_t(faces_te), to_t(neigh_te, torch.long)

    views_tr, mlabels_tr, _ = load_mv_split("train")
    views_te, mlabels_te, _ = load_mv_split("test")
    my_train, my_test = le.transform(mlabels_tr), le.transform(mlabels_te)
    views_tr_t, views_te_t = to_t(views_tr), to_t(views_te)

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet").set_index("key")
    X_train, scaler, _ = build_feature_matrix(df.loc[keys_tr].reset_index())
    tab_test_df = df.loc[df.index.isin(np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["keys"].tolist())].reset_index()
    X_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)
    X_train_t, X_test_t = to_t(X_train), to_t(X_test)

    def run_softmax(model_cls, train_tensors, test_tensors, y_tr, y_te, extra_ctor_args=()):
        # y_tr/y_te MUST be the label array in the same row-order as
        # train_tensors/test_tensors - VoxelCNN/MVCNN's own tensor caches
        # (train_mv.npz etc.) are NOT in the same row order as the
        # canonical faces/points split (see full_evaluation.py's docstring),
        # so passing the wrong one silently trains against misaligned
        # labels (caught here: MVCNN never learned above chance until this
        # was parameterized instead of closing over the faces-split labels).
        accs = []
        for inst in INSTANCES:
            t0 = time.perf_counter()
            model = model_cls(*extra_ctor_args, n_classes, dropout=inst["dropout"]).to(DEVICE)
            _, test_acc, _, _, _, _ = _train_core(
                model, train_tensors, y_tr, test_tensors, y_te,
                epochs=TUNE_EPOCHS, batch_size=inst["batch_size"], lr=inst["lr"], patience=TUNE_PATIENCE,
            )
            print(f"  {inst['name']}: test_acc={test_acc:.4f} ({time.perf_counter()-t0:.1f}s)")
            accs.append(test_acc)
        return accs

    results = {
        "instances": [i["name"] for i in INSTANCES],
        "models": {},
        "instance_hyperparameters": {
            "softmax_nets (MeshFaceNet/MeshGAT/MVCNN/FusionNet)": INSTANCES,
            "MetricEmbeddingNet_KNN": METRIC_INSTANCES,
        },
    }

    def save():
        # Written after every model, not just at the end - a GPU OOM on
        # a later model (this GPU is shared with the desktop) shouldn't
        # throw away every already-completed model's results.
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n=== MeshFaceNet ===")
    results["models"]["MeshFaceNet"] = run_softmax(MeshFaceNet, (faces_tr_t, neigh_tr_t), (faces_te_t, neigh_te_t), y_train, y_test)
    save()

    print("\n=== MeshGAT ===")
    results["models"]["MeshGAT"] = run_softmax(MeshGAT, (faces_tr_t, neigh_tr_t), (faces_te_t, neigh_te_t), y_train, y_test)
    save()

    print("\n=== MVCNN ===")
    results["models"]["MVCNN"] = run_softmax(MVCNN, (views_tr_t,), (views_te_t,), my_train, my_test)
    save()

    print("\n=== FusionNet ===")
    results["models"]["FusionNet"] = run_softmax(
        FusionNet, (faces_tr_t, neigh_tr_t, X_train_t), (faces_te_t, neigh_te_t, X_test_t), y_train, y_test,
        extra_ctor_args=(X_train.shape[1],),
    )
    save()

    print("\n=== MetricEmbeddingNet_KNN ===")
    metric_accs = []
    for inst in METRIC_INSTANCES:
        t0 = time.perf_counter()
        torch.cuda.empty_cache()
        model, _, _, _, _ = train_metric_core(
            faces_tr, neigh_tr, y_train, n_classes,
            lr=inst["lr"], margin=inst["margin"], samples_per_class=inst["samples_per_class"], epochs=TUNE_EPOCHS,
        )
        test_acc, _, _ = embed_knn_eval(model, faces_tr, neigh_tr, y_train, faces_te, neigh_te, y_test)
        print(f"  {inst['name']}: test_acc={test_acc:.4f} ({time.perf_counter()-t0:.1f}s)")
        metric_accs.append(test_acc)
        results["models"]["MetricEmbeddingNet_KNN"] = list(metric_accs)
        save()

    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

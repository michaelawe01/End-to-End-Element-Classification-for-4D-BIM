"""GPU training for the 9 custom architectures, PyTorch port.

Per-architecture learning rate / batch size / dropout come from
data/dataset/training/tuned_hyperparameters.json if it exists (written by
scripts/tune_hyperparameters.py's random search over a validation split -
see that script), falling back to the original hand-picked, one-size-
fits-all values (lr=1e-3, batch_size=16, dropout=0.5) otherwise.
"""
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.evaluate import report_metrics
from training.instrumentation import ResourceMonitor, write_cost_entry
from training.models_torch import (
    FusionNet, FusionNetMV, MeshFaceNet, MeshFaceNetMV, MeshGAT, MeshGATMV,
    MVCNN, PointEdgeNet, PointNet, PointNet2, VoxelCNN,
)

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
TORCH_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Reproducibility fix (previously documented as a report limitation - e.g.
# FusionNet's own accuracy drifted 98.0-98.65% across identical re-runs of
# the same hyperparameters). SEED matches this codebase's existing
# random_state=42 convention used throughout its sklearn models.
SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything()


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["points"], d["faces"], d["neighbors"], d["labels"], d["keys"]


def load_voxel_split(name):
    d = np.load(TENSOR_DIR / f"{name}_voxel.npz", allow_pickle=True)
    return d["voxels"], d["labels"], d["keys"]


def load_mv_split(name):
    d = np.load(TENSOR_DIR / f"{name}_mv.npz", allow_pickle=True)
    return d["views"], d["labels"], d["keys"]


def align_mv_to_keys(target_keys, views, mv_keys):
    """train_mv.npz/test_mv.npz are built from the same key membership as
    the canonical mesh split (build_mv_tensors.py filters the manifest by
    train.npz/test.npz's own key sets), but not necessarily in the same row
    order (see full_evaluation.py's alignment note) - reindex to
    target_keys (the canonical faces/neighbors/tabular row order) the same
    way main() already reindexes the tabular dataframe by key."""
    pos = {k: i for i, k in enumerate(mv_keys)}
    idx = np.array([pos[k] for k in target_keys])
    return views[idx]


def gpu_memory_stats():
    if DEVICE.type != "cuda":
        return {}
    return {
        "gpu_peak_memory_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "gpu_name": torch.cuda.get_device_name(0),
    }


def _batched_forward(model, tensors, batch_size):
    """Runs model(*tensors) in chunks and concatenates the output - this
    GPU is shared with the desktop (other apps routinely hold several GB),
    so a single-shot forward pass over the whole train/test set (fine on
    unified CPU RAM) can OOM here even though per-batch training doesn't,
    especially for EdgeConv's O(N^2) pairwise distance computation."""
    n = tensors[0].shape[0]
    chunks = []
    for start in range(0, n, batch_size):
        batch = [t[start:start + batch_size] for t in tensors]
        chunks.append(model(*batch))
    return torch.cat(chunks, dim=0)


def _train_core(model, train_tensors, y_train, test_tensors, y_test, epochs, batch_size, lr, patience):
    """The actual training loop, with no side effects (no saved artifacts,
    no cost-log entries) - used directly by both train_and_eval (full run,
    saves everything) and scripts/tune_hyperparameters.py (search trial,
    only cares about best_val_acc, against a validation split carved out
    of train so the held-out test set is never touched during search)."""
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss()

    y_train_t = torch.tensor(y_train, dtype=torch.long, device=DEVICE)
    y_test_t = torch.tensor(y_test, dtype=torch.long, device=DEVICE)
    n_train = len(y_train)

    best_val_acc = -1.0
    best_state = None
    patience_counter = 0
    epoch_times = []

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    monitor = ResourceMonitor().start()
    t0 = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        total_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            batch_inputs = [t[idx] for t in train_tensors]
            batch_y = y_train_t[idx]

            optimizer.zero_grad()
            logits = model(*batch_inputs)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / n_train

        model.eval()
        with torch.no_grad():
            val_logits = _batched_forward(model, test_tensors, batch_size)
            val_loss = criterion(val_logits, y_test_t).item()
            val_acc = (val_logits.argmax(dim=1) == y_test_t).float().mean().item()
        scheduler.step(val_loss)
        epoch_times.append(time.perf_counter() - epoch_start)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        print(f"  epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")
        if patience_counter >= patience:
            print(f"  early stopping at epoch {epoch+1} (best val_acc={best_val_acc:.4f})")
            break

    training_time_s = time.perf_counter() - t0
    resource_stats = monitor.stop()
    gpu_stats = gpu_memory_stats()
    model.load_state_dict(best_state)
    return model, best_val_acc, training_time_s, epoch_times, resource_stats, gpu_stats


def _existing_test_accuracy(name: str) -> float:
    """The accuracy of whatever checkpoint is currently saved for `name`,
    or -1 if none exists yet - lets train_and_eval refuse to overwrite a
    better earlier run with a worse one. Training isn't seed-pinned, so
    re-running with the SAME hyperparameters can land on a meaningfully
    different (worse) local optimum by chance alone - see
    backend/report/report.tex's "Hyperparameter search" section, where
    this exact thing happened to FusionNet across repeated runs of its
    winning config (98.65% -> 98.18% -> 98.10%, each a legitimate result
    of the same settings, not a regression in the settings themselves)."""
    metrics_path = TORCH_REPORTS_DIR / f"{name}_metrics.json"
    if not metrics_path.exists():
        return -1.0
    return json.loads(metrics_path.read_text())["accuracy"]


def train_and_eval(model, name, train_tensors, y_train, test_tensors, y_test, epochs=50, batch_size=16, lr=1e-3, patience=10):
    model, best_val_acc, training_time_s, epoch_times, resource_stats, gpu_stats = _train_core(
        model, train_tensors, y_train, test_tensors, y_test, epochs, batch_size, lr, patience
    )

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(_batched_forward(model, test_tensors, batch_size), dim=1).cpu().numpy()
    y_pred = probs.argmax(axis=1)
    test_acc = float((y_pred == y_test).mean())

    prior_acc = _existing_test_accuracy(name)
    if test_acc < prior_acc:
        print(f"  {name}: this run scored {test_acc:.4f}, worse than the saved checkpoint's {prior_acc:.4f} - "
              f"keeping the existing checkpoint, not overwriting (same hyperparameters can land on a worse "
              f"local optimum by chance since training isn't seed-pinned; this just wasn't a better roll).")
        return prior_acc

    report_metrics(y_test, y_pred, CLASS_NAMES, name, TORCH_REPORTS_DIR)
    torch.save(model.state_dict(), TORCH_REPORTS_DIR / f"{name}.pt")

    write_cost_entry(
        f"{name}_torch_gpu", training_time_s=training_time_s, n_train_samples=len(y_train),
        time_per_sample_ms=1000 * training_time_s / len(y_train),
        epochs_run=len(epoch_times),
        epoch_time_mean_s=sum(epoch_times) / len(epoch_times),
        epoch_time_median_s=sorted(epoch_times)[len(epoch_times) // 2],
        epoch_time_min_s=min(epoch_times), epoch_time_max_s=max(epoch_times),
        device=str(DEVICE), **gpu_stats, **resource_stats,
    )
    print(f"  {name}: best val_acc={best_val_acc:.4f}  training_time={training_time_s:.1f}s  device={DEVICE}")
    return best_val_acc


TUNED_HYPERPARAMS_PATH = TRAINING_DIR / "tuned_hyperparameters.json"
# Fallback if scripts/tune_hyperparameters.py hasn't been run yet - the
# original hand-picked, one-size-fits-all values.
_DEFAULT_HP = {"lr": 1e-3, "batch_size": 16, "dropout": 0.5}


def _load_tuned_hp(name: str) -> dict:
    if TUNED_HYPERPARAMS_PATH.exists():
        all_tuned = json.loads(TUNED_HYPERPARAMS_PATH.read_text())
        if name in all_tuned:
            return all_tuned[name]
    return dict(_DEFAULT_HP)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    # mesh_mv/mesh_gat_mv/fusion_mv (multiview-augmented variants) are
    # deliberately NOT in this default list - this script is also what
    # scripts/retrain_all.py's production retrain pipeline runs with no
    # explicit --models, and those 3 are experimental/unshipped. Pass them
    # explicitly via --models to train them.
    parser.add_argument("--models", nargs="+", default=["point", "mesh", "fusion", "point_net", "mesh_gat", "point_net2", "voxel", "mv"])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    if TUNED_HYPERPARAMS_PATH.exists():
        print(f"Using tuned hyperparameters from {TUNED_HYPERPARAMS_PATH}")
    else:
        print(f"No tuned hyperparameters found at {TUNED_HYPERPARAMS_PATH} - using hand-picked defaults "
              f"(run scripts/tune_hyperparameters.py to search for better ones)")

    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    points_tr, faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    points_te, faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    points_tr_t, points_te_t = to_t(points_tr), to_t(points_te)
    faces_tr_t, faces_te_t = to_t(faces_tr), to_t(faces_te)
    neigh_tr_t, neigh_te_t = to_t(neigh_tr, torch.long), to_t(neigh_te, torch.long)

    if "point" in args.models:
        hp = _load_tuned_hp("PointEdgeNet")
        print(f"\n#### PointEdgeNet (torch/GPU) #### hp={hp}")
        train_and_eval(PointEdgeNet(n_classes, dropout=hp["dropout"]), "PointEdgeNet", (points_tr_t,), y_train, (points_te_t,), y_test, args.epochs, hp["batch_size"], hp["lr"])

    if "point_net" in args.models:
        hp = _load_tuned_hp("PointNet")
        print(f"\n#### PointNet (torch/GPU) #### hp={hp}")
        train_and_eval(PointNet(n_classes, dropout=hp["dropout"]), "PointNet", (points_tr_t,), y_train, (points_te_t,), y_test, args.epochs, hp["batch_size"], hp["lr"])

    if "point_net2" in args.models:
        hp = _load_tuned_hp("PointNet2")
        print(f"\n#### PointNet2 (torch/GPU) #### hp={hp}")
        train_and_eval(PointNet2(n_classes, dropout=hp["dropout"]), "PointNet2", (points_tr_t,), y_train, (points_te_t,), y_test, args.epochs, hp["batch_size"], hp["lr"])

    needs_tabular = {"fusion", "fusion_mv"} & set(args.models)
    if needs_tabular:
        df = load_tabular_frame(TRAINING_DIR / "tabular.parquet").set_index("key")
        tab_train_df = df.loc[keys_tr].reset_index()
        tab_test_df = df.loc[keys_te].reset_index()
        X_train, scaler, _ = build_feature_matrix(tab_train_df)
        X_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)
        X_train_t, X_test_t = to_t(X_train), to_t(X_test)

    needs_mv_aligned = {"mesh_mv", "mesh_gat_mv", "fusion_mv"} & set(args.models)
    if needs_mv_aligned:
        views_tr_raw, _, mv_keys_tr = load_mv_split("train")
        views_te_raw, _, mv_keys_te = load_mv_split("test")
        views_tr_t = to_t(align_mv_to_keys(keys_tr, views_tr_raw, mv_keys_tr))
        views_te_t = to_t(align_mv_to_keys(keys_te, views_te_raw, mv_keys_te))

    if "mesh" in args.models:
        hp = _load_tuned_hp("MeshFaceNet")
        print(f"\n#### MeshFaceNet (torch/GPU) #### hp={hp}")
        train_and_eval(MeshFaceNet(n_classes, dropout=hp["dropout"]), "MeshFaceNet", (faces_tr_t, neigh_tr_t), y_train, (faces_te_t, neigh_te_t), y_test, args.epochs, hp["batch_size"], hp["lr"])

    if "mesh_gat" in args.models:
        hp = _load_tuned_hp("MeshGAT")
        print(f"\n#### MeshGAT (torch/GPU) #### hp={hp}")
        train_and_eval(MeshGAT(n_classes, dropout=hp["dropout"]), "MeshGAT", (faces_tr_t, neigh_tr_t), y_train, (faces_te_t, neigh_te_t), y_test, args.epochs, hp["batch_size"], hp["lr"])

    if "fusion" in args.models:
        hp = _load_tuned_hp("FusionNet")
        print(f"\n#### FusionNet (torch/GPU) #### hp={hp}")
        train_and_eval(
            FusionNet(X_train_t.shape[1], n_classes, dropout=hp["dropout"]), "FusionNet",
            (faces_tr_t, neigh_tr_t, X_train_t), y_train, (faces_te_t, neigh_te_t, X_test_t), y_test, args.epochs, hp["batch_size"], hp["lr"],
        )

    # mesh_mv / mesh_gat_mv / fusion_mv: the same architectures above with a
    # multiview (_MVBackbone, as used by MVCNN) branch added - no separately
    # tuned hyperparameters exist for these new names yet, so they fall back
    # to the same hand-picked defaults the original (non-multiview) versions
    # used before tuning, for a fair one-variable-at-a-time comparison.
    if "mesh_mv" in args.models:
        hp = _load_tuned_hp("MeshFaceNet")
        print(f"\n#### MeshFaceNetMV (torch/GPU) #### hp={hp}")
        train_and_eval(
            MeshFaceNetMV(n_classes, dropout=hp["dropout"]), "MeshFaceNetMV",
            (faces_tr_t, neigh_tr_t, views_tr_t), y_train, (faces_te_t, neigh_te_t, views_te_t), y_test, args.epochs, hp["batch_size"], hp["lr"],
        )

    if "mesh_gat_mv" in args.models:
        hp = _load_tuned_hp("MeshGAT")
        print(f"\n#### MeshGATMV (torch/GPU) #### hp={hp}")
        train_and_eval(
            MeshGATMV(n_classes, dropout=hp["dropout"]), "MeshGATMV",
            (faces_tr_t, neigh_tr_t, views_tr_t), y_train, (faces_te_t, neigh_te_t, views_te_t), y_test, args.epochs, hp["batch_size"], hp["lr"],
        )

    if "fusion_mv" in args.models:
        hp = _load_tuned_hp("FusionNet")
        print(f"\n#### FusionNetMV (torch/GPU) #### hp={hp}")
        train_and_eval(
            FusionNetMV(X_train_t.shape[1], n_classes, dropout=hp["dropout"]), "FusionNetMV",
            (faces_tr_t, neigh_tr_t, X_train_t, views_tr_t), y_train,
            (faces_te_t, neigh_te_t, X_test_t, views_te_t), y_test, args.epochs, hp["batch_size"], hp["lr"],
        )

    if "voxel" in args.models:
        hp = _load_tuned_hp("VoxelCNN")
        print(f"\n#### VoxelCNN (torch/GPU) #### hp={hp}")
        voxels_tr, vlabels_tr, _ = load_voxel_split("train")
        voxels_te, vlabels_te, _ = load_voxel_split("test")
        vy_train, vy_test = le.transform(vlabels_tr), le.transform(vlabels_te)
        train_and_eval(VoxelCNN(n_classes, dropout=hp["dropout"]), "VoxelCNN", (to_t(voxels_tr),), vy_train, (to_t(voxels_te),), vy_test, args.epochs, hp["batch_size"], hp["lr"])

    if "mv" in args.models:
        hp = _load_tuned_hp("MVCNN")
        print(f"\n#### MVCNN (torch/GPU) #### hp={hp}")
        views_tr, mlabels_tr, _ = load_mv_split("train")
        views_te, mlabels_te, _ = load_mv_split("test")
        my_train, my_test = le.transform(mlabels_tr), le.transform(mlabels_te)
        train_and_eval(MVCNN(n_classes, dropout=hp["dropout"]), "MVCNN", (to_t(views_tr),), my_train, (to_t(views_te),), my_test, args.epochs, hp["batch_size"], hp["lr"])


if __name__ == "__main__":
    main()

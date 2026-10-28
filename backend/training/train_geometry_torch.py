"""GPU training for the 9 custom architectures, PyTorch port. Same data,
same train/test split, same hyperparameters as the Keras originals
(training/train_geometry.py, train_metric.py) - the only thing that
changes is the backend and the hardware (RTX 4080 via CUDA, vs CPU-only
TensorFlow previously), so the timing comparison in the report is a fair
"same architecture, different backend+hardware" measurement, not an
apples-to-oranges one.
"""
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
    FusionNet, MeshFaceNet, MeshGAT, MVCNN, PointEdgeNet, PointNet, PointNet2, VoxelCNN,
)

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
TORCH_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["points"], d["faces"], d["neighbors"], d["labels"], d["keys"]


def load_voxel_split(name):
    d = np.load(TENSOR_DIR / f"{name}_voxel.npz", allow_pickle=True)
    return d["voxels"], d["labels"], d["keys"]


def load_mv_split(name):
    d = np.load(TENSOR_DIR / f"{name}_mv.npz", allow_pickle=True)
    return d["views"], d["labels"], d["keys"]


def gpu_memory_stats():
    if DEVICE.type != "cuda":
        return {}
    return {
        "gpu_peak_memory_mb": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "gpu_name": torch.cuda.get_device_name(0),
    }


def train_and_eval(model, name, train_tensors, y_train, test_tensors, y_test, epochs=50, batch_size=16, lr=1e-3):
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
    patience = 10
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
            val_logits = model(*test_tensors)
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
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(*test_tensors), dim=1).cpu().numpy()
    y_pred = probs.argmax(axis=1)
    report_metrics(y_test, y_pred, CLASS_NAMES, name, TORCH_REPORTS_DIR)
    torch.save(model.state_dict(), TORCH_REPORTS_DIR / f"{name}.pt")

    write_cost_entry(
        f"{name}_torch_gpu", training_time_s=training_time_s, n_train_samples=n_train,
        time_per_sample_ms=1000 * training_time_s / n_train,
        epochs_run=len(epoch_times),
        epoch_time_mean_s=sum(epoch_times) / len(epoch_times),
        epoch_time_median_s=sorted(epoch_times)[len(epoch_times) // 2],
        epoch_time_min_s=min(epoch_times), epoch_time_max_s=max(epoch_times),
        device=str(DEVICE), **gpu_stats, **resource_stats,
    )
    print(f"  {name}: best val_acc={best_val_acc:.4f}  training_time={training_time_s:.1f}s  device={DEVICE}")
    return best_val_acc


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["point", "mesh", "fusion", "point_net", "mesh_gat", "point_net2", "voxel", "mv"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))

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
        print("\n#### PointEdgeNet (torch/GPU) ####")
        train_and_eval(PointEdgeNet(n_classes), "PointEdgeNet", (points_tr_t,), y_train, (points_te_t,), y_test, args.epochs, args.batch_size)

    if "point_net" in args.models:
        print("\n#### PointNet (torch/GPU) ####")
        train_and_eval(PointNet(n_classes), "PointNet", (points_tr_t,), y_train, (points_te_t,), y_test, args.epochs, args.batch_size)

    if "point_net2" in args.models:
        print("\n#### PointNet2 (torch/GPU) ####")
        train_and_eval(PointNet2(n_classes), "PointNet2", (points_tr_t,), y_train, (points_te_t,), y_test, args.epochs, args.batch_size)

    needs_tabular = {"fusion"} & set(args.models)
    if needs_tabular:
        df = load_tabular_frame(TRAINING_DIR / "tabular.parquet").set_index("key")
        tab_train_df = df.loc[keys_tr].reset_index()
        tab_test_df = df.loc[keys_te].reset_index()
        X_train, scaler, _ = build_feature_matrix(tab_train_df)
        X_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)
        X_train_t, X_test_t = to_t(X_train), to_t(X_test)

    if "mesh" in args.models:
        print("\n#### MeshFaceNet (torch/GPU) ####")
        train_and_eval(MeshFaceNet(n_classes), "MeshFaceNet", (faces_tr_t, neigh_tr_t), y_train, (faces_te_t, neigh_te_t), y_test, args.epochs, args.batch_size)

    if "mesh_gat" in args.models:
        print("\n#### MeshGAT (torch/GPU) ####")
        train_and_eval(MeshGAT(n_classes), "MeshGAT", (faces_tr_t, neigh_tr_t), y_train, (faces_te_t, neigh_te_t), y_test, args.epochs, args.batch_size)

    if "fusion" in args.models:
        print("\n#### FusionNet (torch/GPU) ####")
        train_and_eval(
            FusionNet(X_train_t.shape[1], n_classes), "FusionNet",
            (faces_tr_t, neigh_tr_t, X_train_t), y_train, (faces_te_t, neigh_te_t, X_test_t), y_test, args.epochs, args.batch_size,
        )

    if "voxel" in args.models:
        print("\n#### VoxelCNN (torch/GPU) ####")
        voxels_tr, vlabels_tr, _ = load_voxel_split("train")
        voxels_te, vlabels_te, _ = load_voxel_split("test")
        vy_train, vy_test = le.transform(vlabels_tr), le.transform(vlabels_te)
        train_and_eval(VoxelCNN(n_classes), "VoxelCNN", (to_t(voxels_tr),), vy_train, (to_t(voxels_te),), vy_test, args.epochs, args.batch_size)

    if "mv" in args.models:
        print("\n#### MVCNN (torch/GPU) ####")
        views_tr, mlabels_tr, _ = load_mv_split("train")
        views_te, mlabels_te, _ = load_mv_split("test")
        my_train, my_test = le.transform(mlabels_tr), le.transform(mlabels_te)
        train_and_eval(MVCNN(n_classes), "MVCNN", (to_t(views_tr),), my_train, (to_t(views_te),), my_test, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()

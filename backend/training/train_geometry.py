"""Trains every geometry-learning architecture (PointEdgeNet, MeshFaceNet,
FusionNet, PointNet, MeshGAT, PointNet2, VoxelCNN, MVCNN) on the cached
tensors, using the same train/test split as the tabular baseline for a
direct, fair comparison."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.evaluate import report_metrics
from training.instrumentation import EpochTimingCallback, ResourceMonitor, write_cost_entry
from training.models import (
    build_fusion_net, build_mesh_face_net, build_mesh_gat_net, build_mv_net,
    build_point_edge_net, build_point_net, build_point_net2, build_voxel_net,
)

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["points"], d["faces"], d["neighbors"], d["labels"], d["keys"]


def load_voxel_split(name):
    d = np.load(TENSOR_DIR / f"{name}_voxel.npz", allow_pickle=True)
    return d["voxels"], d["labels"], d["keys"]


def load_mv_split(name):
    d = np.load(TENSOR_DIR / f"{name}_mv.npz", allow_pickle=True)
    return d["views"], d["labels"], d["keys"]


def train_and_eval(model, train_inputs, y_train, test_inputs, y_test, name, epochs, batch_size):
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early_stop = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True)
    reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)
    epoch_timer = EpochTimingCallback()

    monitor = ResourceMonitor().start()
    t0 = time.perf_counter()
    model.fit(
        train_inputs, y_train,
        validation_data=(test_inputs, y_test),
        epochs=epochs, batch_size=batch_size,
        callbacks=[early_stop, reduce_lr, epoch_timer], verbose=2,
    )
    training_time_s = time.perf_counter() - t0
    resource_stats = monitor.stop()

    n_train = y_train.shape[0] if hasattr(y_train, "shape") else len(y_train)
    epoch_times = epoch_timer.epoch_times
    write_cost_entry(
        name, training_time_s=training_time_s, n_train_samples=n_train,
        time_per_sample_ms=1000 * training_time_s / n_train,
        epochs_run=len(epoch_times),
        epoch_time_mean_s=sum(epoch_times) / len(epoch_times) if epoch_times else None,
        epoch_time_median_s=sorted(epoch_times)[len(epoch_times) // 2] if epoch_times else None,
        epoch_time_min_s=min(epoch_times) if epoch_times else None,
        epoch_time_max_s=max(epoch_times) if epoch_times else None,
        **resource_stats,
    )

    probs = model.predict(test_inputs, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    report_metrics(y_test, y_pred, CLASS_NAMES, name, REPORTS_DIR)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(REPORTS_DIR / f"{name}.keras")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+",
        default=["point", "mesh", "fusion", "point_net", "mesh_gat", "point_net2", "voxel", "mv"],
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    needs_points = {"point", "point_net", "point_net2"}
    needs_mesh = {"mesh", "mesh_gat", "fusion"}
    if needs_points & set(args.models) or needs_mesh & set(args.models):
        points_tr, faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
        points_te, faces_te, neigh_te, labels_te, keys_te = load_split("test")
        y_train = le.transform(labels_tr)
        y_test = le.transform(labels_te)

    if "point" in args.models:
        print("\n#### PointEdgeNet (DGCNN-inspired, dynamic k-NN graph) ####")
        model = build_point_edge_net(points_tr.shape[1], n_classes)
        train_and_eval(model, points_tr, y_train, points_te, y_test, "PointEdgeNet", args.epochs, args.batch_size)

    if "point_net" in args.models:
        print("\n#### PointNet (vanilla, no graph - EdgeConv ablation) ####")
        model = build_point_net(points_tr.shape[1], n_classes)
        train_and_eval(model, points_tr, y_train, points_te, y_test, "PointNet", args.epochs, args.batch_size)

    if "point_net2" in args.models:
        print("\n#### PointNet2 (hierarchical set abstraction) ####")
        model = build_point_net2(points_tr.shape[1], n_classes)
        train_and_eval(model, points_tr, y_train, points_te, y_test, "PointNet2", args.epochs, args.batch_size)

    if needs_mesh & set(args.models):
        df = load_tabular_frame(TRAINING_DIR / "tabular.parquet").set_index("key")
        tab_train_df = df.loc[keys_tr].reset_index()
        tab_test_df = df.loc[keys_te].reset_index()
        X_train, scaler, _ = build_feature_matrix(tab_train_df)
        X_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)

    if "mesh" in args.models:
        print("\n#### MeshFaceNet (MeshNet-inspired, fixed-max neighbor agg) ####")
        model = build_mesh_face_net(faces_tr.shape[1], n_classes)
        train_and_eval(model, [faces_tr, neigh_tr], y_train, [faces_te, neigh_te], y_test, "MeshFaceNet", args.epochs, args.batch_size)

    if "mesh_gat" in args.models:
        print("\n#### MeshGAT (MeshFaceNet + learned attention neighbor agg) ####")
        model = build_mesh_gat_net(faces_tr.shape[1], n_classes)
        train_and_eval(model, [faces_tr, neigh_tr], y_train, [faces_te, neigh_te], y_test, "MeshGAT", args.epochs, args.batch_size)

    if "fusion" in args.models:
        print("\n#### FusionNet (ours: MeshFaceNet + TabularMLP) ####")
        model = build_fusion_net(faces_tr.shape[1], X_train.shape[1], n_classes)
        train_and_eval(
            model, [faces_tr, neigh_tr, X_train], y_train,
            [faces_te, neigh_te, X_test], y_test, "FusionNet", args.epochs, args.batch_size,
        )

    if "voxel" in args.models:
        print("\n#### VoxelCNN (volumetric 3D-conv) ####")
        voxels_tr, vlabels_tr, _ = load_voxel_split("train")
        voxels_te, vlabels_te, _ = load_voxel_split("test")
        vy_train = le.transform(vlabels_tr)
        vy_test = le.transform(vlabels_te)
        model = build_voxel_net(voxels_tr.shape[1], n_classes)
        train_and_eval(model, voxels_tr, vy_train, voxels_te, vy_test, "VoxelCNN", args.epochs, args.batch_size)

    if "mv" in args.models:
        print("\n#### MVCNN (multi-view 2D-CNN + view pooling) ####")
        views_tr, mlabels_tr, _ = load_mv_split("train")
        views_te, mlabels_te, _ = load_mv_split("test")
        my_train = le.transform(mlabels_tr)
        my_test = le.transform(mlabels_te)
        model = build_mv_net(views_tr.shape[1], views_tr.shape[2], n_classes)
        train_and_eval(model, views_tr, my_train, views_te, my_test, "MVCNN", args.epochs, args.batch_size)


if __name__ == "__main__":
    main()

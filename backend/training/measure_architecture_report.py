"""Measures the parts of the architecture-comparison report that don't
require retraining: model complexity (parameter counts, file size),
inference latency (single-element and batch, on the existing saved
models), probability calibration (Brier score, log loss, ECE) for all 19
models, and permutation importance for the 10 tabular-input models.

Deliberately NOT attempted here (see the report's "scope and limitations"
section for why): exact FLOPs/MACs (approximated separately, from layer
shapes, not measured at runtime), SHAP beyond LightGBM (tree explainers
are fast and exact; kernel/deep explainers for the other 18 models would
each take as long as a full retrain to run well), energy consumption (no
power-monitoring hardware available).

Deep nets are measured from their GPU-trained torch_gpu/*.pt artifacts
(see training/train_geometry_torch.py, train_metric_torch.py) - this
machine has a working CUDA-enabled PyTorch build (an RTX 4080), it's only
TensorFlow that has no GPU path on native Windows, so the Keras versions
of these architectures are never used for inference and would just
measure a different thing than what elclassify actually serves.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import torch
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.full_evaluation import CLASSICAL_MODEL_NAMES, load_aux_split, load_split, reindex_to_canonical
from training.models_torch import (
    FusionNet, MeshFaceNet, MeshGAT, MetricEmbeddingNet, MVCNN,
    PointEdgeNet, PointNet, PointNet2, VoxelCNN,
)

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
OUT_PATH = REPORTS_DIR / "architecture_report.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_SINGLE_TIMING = 60  # how many individually-timed single-element predictions per model
N_PERMUTATION_REPEATS = 10


# --------------------------------------------------------- complexity ---

def torch_param_counts(model) -> dict:
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    non_trainable = int(sum(p.numel() for p in model.parameters() if not p.requires_grad))
    return {"total_params": trainable + non_trainable, "trainable_params": trainable, "non_trainable_params": non_trainable}


def load_torch(model: torch.nn.Module, name: str) -> torch.nn.Module:
    model = model.to(DEVICE)
    model.load_state_dict(torch.load(TORCH_REPORTS_DIR / f"{name}.pt", map_location=DEVICE))
    model.eval()
    return model


def torch_predict_proba(model: torch.nn.Module, *inputs: torch.Tensor, batch_size: int = 32) -> np.ndarray:
    """Batched so a full-test-set call can't OOM on this shared GPU (same
    issue as training/train_geometry_torch.py's validation pass) - a
    no-op loop of one iteration for the single-element timing calls."""
    n = inputs[0].shape[0]
    with torch.no_grad():
        chunks = [
            torch.softmax(model(*[t[s:s + batch_size] for t in inputs]), dim=1)
            for s in range(0, n, batch_size)
        ]
        return torch.cat(chunks, dim=0).cpu().numpy()


def sklearn_param_count(name: str, model) -> int:
    if name == "LogisticRegression":
        return int(model.coef_.size + model.intercept_.size)
    if name == "SVM_RBF":
        return int(model.dual_coef_.size + model.support_vectors_.size + model.intercept_.size)
    if name in ("RandomForest", "ExtraTrees"):
        return int(sum(est.tree_.node_count for est in model.estimators_))
    if name == "DecisionTree":
        return int(model.tree_.node_count)
    if name == "XGBoost":
        return int(len(model.get_booster().trees_to_dataframe()))
    if name == "LightGBM_tabular":
        return int(len(model.booster_.trees_to_dataframe()))
    if name == "KNN":
        return int(model._fit_X.size)  # a k-NN's "parameters" are the entire stored training set
    if name == "GaussianNB":
        return int(model.theta_.size + model.var_.size + model.class_prior_.size)
    if name == "MLP_sklearn":
        return int(sum(c.size for c in model.coefs_) + sum(b.size for b in model.intercepts_))
    raise ValueError(f"no parameter-count rule for {name}")


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


# ----------------------------------------------------------- timing ---

def time_model(predict_fn, X_single_source, n_total: int, n_single: int, rng: np.random.Generator) -> dict:
    """X_single_source: a function(idx) -> single-sample input in whatever
    shape predict_fn expects (so this works identically for a (1, D) numpy
    row or a [faces, neighbors] list of (1, F, C)/(1, F, 3) arrays)."""
    # warm-up call, excluded from timing (first-call overhead - lazy
    # TF graph tracing, sklearn's first predict, etc. - isn't steady-state cost)
    predict_fn(X_single_source(0))

    idx = rng.choice(n_total, size=min(n_single, n_total), replace=False)
    latencies = []
    for i in idx:
        t0 = time.perf_counter()
        predict_fn(X_single_source(int(i)))
        latencies.append(time.perf_counter() - t0)
    latencies = np.array(latencies)

    return {
        "single_element_mean_ms": float(latencies.mean() * 1000),
        "single_element_median_ms": float(np.median(latencies) * 1000),
        "single_element_p95_ms": float(np.percentile(latencies, 95) * 1000),
        "single_element_p99_ms": float(np.percentile(latencies, 99) * 1000),
        "single_element_std_ms": float(latencies.std() * 1000),
    }


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(y_true)) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def brier_score_multiclass(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def calibration_block(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> dict:
    return {
        "brier_score": brier_score_multiclass(y_true, probs, n_classes),
        "log_loss": float(log_loss(y_true, probs, labels=list(range(n_classes)))),
        "expected_calibration_error": expected_calibration_error(y_true, probs),
    }


def main():
    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)
    rng = np.random.default_rng(42)

    points_tr, faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    points_te, faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    df_idx = df.set_index("key")
    tab_train_df = df_idx.loc[keys_tr].reset_index()
    tab_test_df = df_idx.loc[keys_te].reset_index()

    voxels_te_raw, vlabels_te_raw, vkeys_te_raw = load_aux_split("voxel", "voxels", "test")
    voxels_te, _ = reindex_to_canonical(vkeys_te_raw, keys_te, voxels_te_raw, vlabels_te_raw)
    views_te_raw, mlabels_te_raw, mkeys_te_raw = load_aux_split("mv", "views", "test")
    views_te, _ = reindex_to_canonical(mkeys_te_raw, keys_te, views_te_raw, mlabels_te_raw)

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    points_te_t = to_t(points_te)
    faces_te_t, neigh_te_t = to_t(faces_te), to_t(neigh_te, torch.long)
    voxels_te_t, views_te_t = to_t(voxels_te), to_t(views_te)

    results: dict = {"complexity": {}, "inference_timing": {}, "calibration": {}, "permutation_importance": {}}

    # ---------------- tabular + LightGBM: complexity, timing, calibration, permutation importance ----------------
    for name in ["LightGBM_tabular"] + CLASSICAL_MODEL_NAMES:
        path = REPORTS_DIR / f"{name}.joblib"
        bundle = joblib.load(path)
        clf, scaler, feature_names = bundle["model"], bundle["scaler"], bundle["feature_names"]
        X_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)

        results["complexity"][name] = {
            "param_count": sklearn_param_count(name, clf),
            "file_size_mb": file_size_mb(path),
        }

        timing = time_model(lambda x: clf.predict_proba(x), lambda i: X_test[i:i + 1], len(X_test), N_SINGLE_TIMING, rng)
        t0 = time.perf_counter()
        probs = clf.predict_proba(X_test)
        batch_s = time.perf_counter() - t0
        timing["batch_total_s"] = batch_s
        timing["batch_throughput_per_s"] = len(X_test) / batch_s
        results["inference_timing"][name] = timing

        results["calibration"][name] = calibration_block(y_test, probs, n_classes)

        print(f"permutation importance: {name}...")
        # n_jobs capped (not -1/all-24-cores) - spawning that many worker
        # processes at once, each pickling a copy of the fitted model
        # (RandomForest/ExtraTrees ensembles got bigger with more classes)
        # plus X_test, hit a transient PicklingError/MemoryError during the
        # multiprocessing handoff even with plenty of free RAM overall.
        # n_jobs=1 (not 4) - this environment's multiprocessing handoff is
        # currently hitting a hard BrokenProcessPool un-pickling error on
        # every attempt (not just the occasional transient one the n_jobs=4
        # choice above was already hedging against), so trading speed for
        # reliability here rather than chasing the root cause.
        perm = permutation_importance(clf, X_test, y_test, n_repeats=N_PERMUTATION_REPEATS, random_state=42, scoring="f1_macro", n_jobs=1)
        order = np.argsort(-perm.importances_mean)
        results["permutation_importance"][name] = [
            {"feature": feature_names[i], "importance_mean": float(perm.importances_mean[i]), "importance_std": float(perm.importances_std[i])}
            for i in order[:20]
        ]
        print(f"  done: {name}")

    # ---------------- torch (GPU) deep nets: complexity, timing, calibration ----------------
    # PointEdgeNet / PointNet / PointNet2 - point-cloud input
    for name, cls in [("PointEdgeNet", PointEdgeNet), ("PointNet", PointNet), ("PointNet2", PointNet2)]:
        path = TORCH_REPORTS_DIR / f"{name}.pt"
        model = load_torch(cls(n_classes), name)
        results["complexity"][name] = {**torch_param_counts(model), "file_size_mb": file_size_mb(path)}

        timing = time_model(lambda x: torch_predict_proba(model, x), lambda i: points_te_t[i:i + 1], len(points_te), N_SINGLE_TIMING, rng)
        t0 = time.perf_counter()
        probs = torch_predict_proba(model, points_te_t)
        batch_s = time.perf_counter() - t0
        timing["batch_total_s"] = batch_s
        timing["batch_throughput_per_s"] = len(points_te) / batch_s
        results["inference_timing"][name] = timing
        results["calibration"][name] = calibration_block(y_test, probs, n_classes)
        print(f"done: {name}")

    # MeshFaceNet / MeshGAT - mesh-face + adjacency input
    for name, cls in [("MeshFaceNet", MeshFaceNet), ("MeshGAT", MeshGAT)]:
        path = TORCH_REPORTS_DIR / f"{name}.pt"
        model = load_torch(cls(n_classes), name)
        results["complexity"][name] = {**torch_param_counts(model), "file_size_mb": file_size_mb(path)}

        timing = time_model(
            lambda x: torch_predict_proba(model, *x),
            lambda i: (faces_te_t[i:i + 1], neigh_te_t[i:i + 1]), len(faces_te), N_SINGLE_TIMING, rng,
        )
        t0 = time.perf_counter()
        probs = torch_predict_proba(model, faces_te_t, neigh_te_t)
        batch_s = time.perf_counter() - t0
        timing["batch_total_s"] = batch_s
        timing["batch_throughput_per_s"] = len(faces_te) / batch_s
        results["inference_timing"][name] = timing
        results["calibration"][name] = calibration_block(y_test, probs, n_classes)
        print(f"done: {name}")

    # VoxelCNN
    path = TORCH_REPORTS_DIR / "VoxelCNN.pt"
    model = load_torch(VoxelCNN(n_classes), "VoxelCNN")
    results["complexity"]["VoxelCNN"] = {**torch_param_counts(model), "file_size_mb": file_size_mb(path)}
    timing = time_model(lambda x: torch_predict_proba(model, x), lambda i: voxels_te_t[i:i + 1], len(voxels_te), N_SINGLE_TIMING, rng)
    t0 = time.perf_counter()
    probs = torch_predict_proba(model, voxels_te_t)
    batch_s = time.perf_counter() - t0
    timing["batch_total_s"] = batch_s
    timing["batch_throughput_per_s"] = len(voxels_te) / batch_s
    results["inference_timing"]["VoxelCNN"] = timing
    results["calibration"]["VoxelCNN"] = calibration_block(y_test, probs, n_classes)
    print("done: VoxelCNN")

    # MVCNN
    path = TORCH_REPORTS_DIR / "MVCNN.pt"
    model = load_torch(MVCNN(n_classes), "MVCNN")
    results["complexity"]["MVCNN"] = {**torch_param_counts(model), "file_size_mb": file_size_mb(path)}
    timing = time_model(lambda x: torch_predict_proba(model, x), lambda i: views_te_t[i:i + 1], len(views_te), N_SINGLE_TIMING, rng)
    t0 = time.perf_counter()
    probs = torch_predict_proba(model, views_te_t)
    batch_s = time.perf_counter() - t0
    timing["batch_total_s"] = batch_s
    timing["batch_throughput_per_s"] = len(views_te) / batch_s
    results["inference_timing"]["MVCNN"] = timing
    results["calibration"]["MVCNN"] = calibration_block(y_test, probs, n_classes)
    print("done: MVCNN")

    # FusionNet - mesh + tabular input. No persisted scaler to load - refit
    # on the train split exactly like train_geometry_torch.py did (a
    # StandardScaler fit is deterministic, so this reproduces the same
    # scaler FusionNet was actually trained against).
    X_train_shared, shared_scaler, _ = build_feature_matrix(tab_train_df)
    X_test_shared, _, _ = build_feature_matrix(tab_test_df, fit_scaler=shared_scaler)
    X_test_shared_t = to_t(X_test_shared)
    path = TORCH_REPORTS_DIR / "FusionNet.pt"
    model = load_torch(FusionNet(X_test_shared.shape[1], n_classes), "FusionNet")
    results["complexity"]["FusionNet"] = {**torch_param_counts(model), "file_size_mb": file_size_mb(path)}
    timing = time_model(
        lambda x: torch_predict_proba(model, *x),
        lambda i: (faces_te_t[i:i + 1], neigh_te_t[i:i + 1], X_test_shared_t[i:i + 1]), len(faces_te), N_SINGLE_TIMING, rng,
    )
    t0 = time.perf_counter()
    probs = torch_predict_proba(model, faces_te_t, neigh_te_t, X_test_shared_t)
    batch_s = time.perf_counter() - t0
    timing["batch_total_s"] = batch_s
    timing["batch_throughput_per_s"] = len(faces_te) / batch_s
    results["inference_timing"]["FusionNet"] = timing
    results["calibration"]["FusionNet"] = calibration_block(y_test, probs, n_classes)
    print("done: FusionNet")

    # MetricEmbeddingNet_KNN - mesh -> embedding -> k-NN vote (no softmax head)
    embed_model = load_torch(MetricEmbeddingNet(64), "MetricEmbeddingNet")
    knn_bundle = joblib.load(TORCH_REPORTS_DIR / "MetricEmbeddingNet_KNN.joblib")
    knn = knn_bundle["knn"]
    emb_path = TORCH_REPORTS_DIR / "MetricEmbeddingNet.pt"
    knn_path = TORCH_REPORTS_DIR / "MetricEmbeddingNet_KNN.joblib"
    embed_params = torch_param_counts(embed_model)
    knn_param_count = int(knn._fit_X.size)  # stores the train embeddings (N x 64)
    results["complexity"]["MetricEmbeddingNet_KNN"] = {
        "total_params": embed_params["total_params"] + knn_param_count,
        "trainable_params": embed_params["trainable_params"],
        "non_trainable_params": embed_params["non_trainable_params"] + knn_param_count,
        "file_size_mb": file_size_mb(emb_path) + file_size_mb(knn_path),
        "note": "embedding net params + k-NN's stored train embeddings (Nx64), since a k-NN's 'parameters' are its reference set",
    }

    def mknn_predict(faces, neigh, batch_size=32):
        n = faces.shape[0]
        with torch.no_grad():
            chunks = [embed_model(faces[s:s + batch_size], neigh[s:s + batch_size]) for s in range(0, n, batch_size)]
            emb = torch.cat(chunks, dim=0).cpu().numpy()
        probs = knn.predict_proba(emb)
        full = np.zeros((probs.shape[0], n_classes))
        full[:, knn.classes_] = probs
        return full

    timing = time_model(lambda x: mknn_predict(*x), lambda i: (faces_te_t[i:i + 1], neigh_te_t[i:i + 1]), len(faces_te), N_SINGLE_TIMING, rng)
    t0 = time.perf_counter()
    probs = mknn_predict(faces_te_t, neigh_te_t)
    batch_s = time.perf_counter() - t0
    timing["batch_total_s"] = batch_s
    timing["batch_throughput_per_s"] = len(faces_te) / batch_s
    results["inference_timing"]["MetricEmbeddingNet_KNN"] = timing
    results["calibration"]["MetricEmbeddingNet_KNN"] = calibration_block(y_test, probs, n_classes)
    print("done: MetricEmbeddingNet_KNN")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=None))
    print(f"\nWrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

"""Measures the parts of the architecture-comparison report that don't
require retraining: model complexity (parameter counts, file size),
inference latency (single-element and batch, on the existing saved
models), probability calibration (Brier score, log loss, ECE), and
permutation importance for the 5 tabular-input classical models - across
this report's 8-model lineup.

Deliberately NOT attempted here (see the report's "scope and limitations"
section for why): exact FLOPs/MACs (approximated separately, from layer
shapes, not measured at runtime), SHAP beyond LightGBM (tree explainers
are fast and exact; a kernel/deep explainer for FusionNetMV or ContextGNN
would each take as long as a full retrain to run well), energy
consumption (no power-monitoring hardware available).

ContextGNN is architecturally different from every other model here: it's
transductive, so a "single-element latency" number doesn't mean the same
thing - there is no way to classify one new element without a forward
pass over the whole graph. The timing block below measures exactly that
(whole-graph forward pass cost), not a per-element number, and the report
states this explicitly as the real deployment cost of this architecture.

StackingEnsemble's complexity/timing are each the sum of its 4 base
models' (RandomForest/LightGBM/XGBoost/FusionNetMV) plus the meta-learner,
since a prediction always requires running every base model first.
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
from training.models_torch import ContextGNN, FusionNetMV
from training.train_context_gnn import GRAPH_PATH, build_edge_index
from training.train_geometry_torch import DEVICE

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
OUT_PATH = REPORTS_DIR / "architecture_report.json"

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
    n = inputs[0].shape[0]
    with torch.no_grad():
        chunks = [
            torch.softmax(model(*[t[s:s + batch_size] for t in inputs]), dim=1)
            for s in range(0, n, batch_size)
        ]
        return torch.cat(chunks, dim=0).cpu().numpy()


def sklearn_param_count(name: str, model) -> int:
    if name in ("RandomForest", "ExtraTrees"):
        return int(sum(est.tree_.node_count for est in model.estimators_))
    if name == "DecisionTree":
        return int(model.tree_.node_count)
    if name == "XGBoost":
        return int(len(model.get_booster().trees_to_dataframe()))
    if name == "LightGBM_tabular":
        return int(len(model.booster_.trees_to_dataframe()))
    if name == "MLP_sklearn":
        return int(sum(c.size for c in model.coefs_) + sum(b.size for b in model.intercepts_))
    raise ValueError(f"no parameter-count rule for {name}")


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


# ----------------------------------------------------------- timing ---

def time_model(predict_fn, X_single_source, n_total: int, n_single: int, rng: np.random.Generator) -> dict:
    predict_fn(X_single_source(0))  # warm-up, excluded from timing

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

    faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    df_idx = df.set_index("key")
    tab_train_df = df_idx.loc[keys_tr].reset_index()
    tab_test_df = df_idx.loc[keys_te].reset_index()

    views_te_raw, mlabels_te_raw, mkeys_te_raw = load_aux_split("mv", "views", "test")
    (views_te,) = reindex_to_canonical(mkeys_te_raw, keys_te, views_te_raw)

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    faces_te_t, neigh_te_t = to_t(faces_te), to_t(neigh_te, torch.long)
    views_te_t = to_t(views_te)

    results: dict = {"complexity": {}, "inference_timing": {}, "calibration": {}, "permutation_importance": {}}

    # ---------------- tabular classical models + LightGBM ----------------
    classical_probs = {}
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
        classical_probs[name] = probs

        print(f"permutation importance: {name}...")
        # n_jobs=1 - this environment's multiprocessing handoff hits a
        # BrokenProcessPool un-pickling error at n_jobs>1; trading speed
        # for reliability rather than chasing the root cause.
        perm = permutation_importance(clf, X_test, y_test, n_repeats=N_PERMUTATION_REPEATS, random_state=42, scoring="f1_macro", n_jobs=1)
        order = np.argsort(-perm.importances_mean)
        # Full ranking (all features, not just the top 20) - this report's
        # feature-necessity analysis (scripts/analyze_feature_importance.py)
        # needs every feature's score to find ones that are inconsequential
        # across every model, not just each model's own top slice.
        results["permutation_importance"][name] = [
            {"feature": feature_names[i], "importance_mean": float(perm.importances_mean[i]), "importance_std": float(perm.importances_std[i])}
            for i in order
        ]
        print(f"  done: {name}")

    # ---------------- FusionNetMV - mesh + tabular + multiview input ----------------
    X_train_shared, shared_scaler, _ = build_feature_matrix(tab_train_df)
    X_test_shared, _, _ = build_feature_matrix(tab_test_df, fit_scaler=shared_scaler)
    X_test_shared_t = to_t(X_test_shared)
    path = TORCH_REPORTS_DIR / "FusionNetMV.pt"
    fnmv_model = load_torch(FusionNetMV(X_test_shared.shape[1], n_classes), "FusionNetMV")
    results["complexity"]["FusionNetMV"] = {**torch_param_counts(fnmv_model), "file_size_mb": file_size_mb(path)}
    timing = time_model(
        lambda x: torch_predict_proba(fnmv_model, *x),
        lambda i: (faces_te_t[i:i + 1], neigh_te_t[i:i + 1], X_test_shared_t[i:i + 1], views_te_t[i:i + 1]), len(faces_te), N_SINGLE_TIMING, rng,
    )
    t0 = time.perf_counter()
    fnmv_probs = torch_predict_proba(fnmv_model, faces_te_t, neigh_te_t, X_test_shared_t, views_te_t)
    batch_s = time.perf_counter() - t0
    timing["batch_total_s"] = batch_s
    timing["batch_throughput_per_s"] = len(faces_te) / batch_s
    results["inference_timing"]["FusionNetMV"] = timing
    results["calibration"]["FusionNetMV"] = calibration_block(y_test, fnmv_probs, n_classes)
    print("done: FusionNetMV")

    # ---------------- ContextGNN - transductive, whole-graph forward pass ----------------
    keys_all = df["key"].tolist()
    X_all, _, _ = build_feature_matrix(df, fit_scaler=shared_scaler)
    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    edge_index = build_edge_index(keys_all, [tuple(e) for e in graph["edges"]]).to(DEVICE)
    X_all_t = to_t(X_all)
    test_mask = np.array([k in set(keys_te.tolist()) for k in keys_all])

    gnn_path = TORCH_REPORTS_DIR / "ContextGNN.pt"
    gnn_model = load_torch(ContextGNN(X_all.shape[1], n_classes), "ContextGNN")
    results["complexity"]["ContextGNN"] = {**torch_param_counts(gnn_model), "file_size_mb": file_size_mb(gnn_path)}

    # Single-element timing is not meaningful here (see module docstring) -
    # measure the one real cost instead: a fresh whole-graph forward pass.
    graph_forward_latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        with torch.no_grad():
            gnn_probs_all = torch.softmax(gnn_model(X_all_t, edge_index), dim=1).cpu().numpy()
        graph_forward_latencies.append(time.perf_counter() - t0)
    results["inference_timing"]["ContextGNN"] = {
        "whole_graph_forward_mean_ms": float(np.mean(graph_forward_latencies) * 1000),
        "whole_graph_forward_std_ms": float(np.std(graph_forward_latencies) * 1000),
        "n_nodes": int(X_all.shape[0]),
        "note": "transductive architecture - classifying even one new element requires a full-graph forward pass, not a per-element call",
    }
    gnn_probs_test = gnn_probs_all[test_mask]
    test_keys_in_mask_order = [k for k, m in zip(keys_all, test_mask) if m]
    (gnn_probs_test,) = reindex_to_canonical(np.array(test_keys_in_mask_order), keys_te, gnn_probs_test)
    results["calibration"]["ContextGNN"] = calibration_block(y_test, gnn_probs_test, n_classes)
    print("done: ContextGNN")

    # ---------------- StackingEnsemble - meta-learner over 4 base models ----------------
    stack_bundle = joblib.load(TORCH_REPORTS_DIR / "StackingEnsemble.joblib")
    meta_learner = stack_bundle["meta_learner"]
    meta_param_count = int(meta_learner.coef_.size + meta_learner.intercept_.size)
    base_param_total = sum(
        results["complexity"][n].get("param_count", results["complexity"][n].get("total_params", 0))
        for n in ["RandomForest", "LightGBM_tabular", "XGBoost", "FusionNetMV"]
    )
    results["complexity"]["StackingEnsemble"] = {
        "meta_learner_param_count": meta_param_count,
        "base_model_param_total": int(base_param_total),
        "total_params": int(base_param_total + meta_param_count),
        "note": "sum of its 4 base models' parameters plus the logistic-regression meta-learner - a prediction always runs every base model first",
    }

    meta_X_test = np.concatenate(
        [classical_probs["RandomForest"], classical_probs["LightGBM_tabular"], classical_probs["XGBoost"], fnmv_probs], axis=1,
    )
    t0 = time.perf_counter()
    stack_probs = meta_learner.predict_proba(meta_X_test)
    meta_batch_s = time.perf_counter() - t0
    base_batch_s = sum(
        results["inference_timing"][n]["batch_total_s"] for n in ["RandomForest", "LightGBM_tabular", "XGBoost", "FusionNetMV"]
    )
    results["inference_timing"]["StackingEnsemble"] = {
        "batch_total_s": base_batch_s + meta_batch_s,
        "batch_throughput_per_s": len(meta_X_test) / (base_batch_s + meta_batch_s),
        "meta_learner_batch_s": meta_batch_s,
        "note": "sum of all 4 base models' batch inference time plus the meta-learner's own (negligible) predict cost",
    }
    results["calibration"]["StackingEnsemble"] = calibration_block(y_test, stack_probs, n_classes)
    print("done: StackingEnsemble")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=None))
    print(f"\nWrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

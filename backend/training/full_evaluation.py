"""Consolidated evaluation pass over every trained model (1 tabular
booster + 9 classical ML + 8 deep nets = 18 total): reloads each saved
model + the shared test split, captures full probability vectors (needed
for ROC/AUC/calibration), and computes everything the evaluation report
charts need. Writes one JSON blob consumed directly by the report artifact.

Alignment note: VoxelCNN and MVCNN read from their own tensor caches
(train_voxel.npz/train_mv.npz), which were built by separately iterating a
Python set - so their row order does NOT match the canonical points/faces
test split's row order, even though it's the same 216 test elements. Every
model's predictions are reindexed to the canonical `keys_te` order (from
test.npz) before being compared, so the model-agreement and per-class
numbers are never accidentally misaligned.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve,
)
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize

from app.config import DATASET_DIR
from training.data import NUMERIC_COLS, build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.models_torch import (
    FusionNet, MeshFaceNet, MeshGAT, MetricEmbeddingNet, MVCNN,
    PointEdgeNet, PointNet, PointNet2, VoxelCNN,
)

# Deep nets are evaluated from their GPU-trained torch_gpu/*.pt artifacts
# (training/train_geometry_torch.py, train_metric_torch.py) rather than the
# Keras versions - TensorFlow has no GPU path on native Windows, and
# elclassify's predictor.py already serves exclusively from these torch
# artifacts, so evaluating anything else would describe models nothing
# actually uses.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSICAL_MODEL_NAMES = [
    "XGBoost", "RandomForest", "ExtraTrees", "DecisionTree", "LogisticRegression",
    "SVM_RBF", "KNN", "GaussianNB", "MLP_sklearn",
]

# family label used to group models in the report
MODEL_FAMILY = {
    "LightGBM_tabular": "tabular_boosting",
    "XGBoost": "tabular_boosting",
    "RandomForest": "tabular_ensemble",
    "ExtraTrees": "tabular_ensemble",
    "DecisionTree": "tabular_tree",
    "LogisticRegression": "tabular_linear",
    "SVM_RBF": "tabular_kernel",
    "KNN": "tabular_instance",
    "GaussianNB": "tabular_probabilistic",
    "MLP_sklearn": "tabular_neural",
    "PointEdgeNet": "deep_point_cloud",
    "PointNet": "deep_point_cloud",
    "PointNet2": "deep_point_cloud",
    "MeshFaceNet": "deep_mesh",
    "MeshGAT": "deep_mesh",
    "FusionNet": "deep_fusion",
    "VoxelCNN": "deep_voxel",
    "MVCNN": "deep_multiview",
    "MetricEmbeddingNet_KNN": "deep_metric_learning",
}

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
OUT_PATH = REPORTS_DIR / "full_evaluation.json"


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["points"], d["faces"], d["neighbors"], d["labels"], d["keys"]


def load_aux_split(suffix, data_key, name):
    d = np.load(TENSOR_DIR / f"{name}_{suffix}.npz", allow_pickle=True)
    return d[data_key], d["labels"], d["keys"]


def reindex_to_canonical(keys_src: np.ndarray, canonical_keys: np.ndarray, *arrays):
    pos = {k: i for i, k in enumerate(keys_src.tolist())}
    idx = np.array([pos[k] for k in canonical_keys.tolist()])
    return tuple(a[idx] for a in arrays)


def metrics_block(y_true, y_pred, probs, class_names):
    n = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n)))

    per_class_roc_auc = {}
    per_class_pr_auc = {}
    roc_curves = {}
    pr_curves = {}
    for i, cls in enumerate(class_names):
        try:
            per_class_roc_auc[cls] = float(roc_auc_score(y_true_bin[:, i], probs[:, i]))
        except ValueError:
            per_class_roc_auc[cls] = None
        try:
            per_class_pr_auc[cls] = float(average_precision_score(y_true_bin[:, i], probs[:, i]))
        except ValueError:
            per_class_pr_auc[cls] = None
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], probs[:, i])
        idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
        roc_curves[cls] = {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()}

        prec, rec, _ = precision_recall_curve(y_true_bin[:, i], probs[:, i])
        idx2 = np.linspace(0, len(rec) - 1, min(60, len(rec))).astype(int)
        pr_curves[cls] = {"recall": rec[idx2].tolist(), "precision": prec[idx2].tolist()}

    macro_auc = float(np.nanmean([v for v in per_class_roc_auc.values() if v is not None]))
    macro_pr_auc = float(np.nanmean([v for v in per_class_pr_auc.values() if v is not None]))

    per_class = {}
    for i, cls in enumerate(class_names):
        mask = y_true == i
        per_class[cls] = {
            "precision": float(precision_score(y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, labels=[i], average="micro", zero_division=0)),
            "support": int(mask.sum()),
            "roc_auc": per_class_roc_auc[cls],
            "pr_auc": per_class_pr_auc[cls],
        }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_roc_auc": macro_auc,
        "macro_pr_auc": macro_pr_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
    }


def calibration_curve_data(y_true_binary, probs_positive_class, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(probs_positive_class, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)
    mean_pred, frac_pos, counts = [], [], []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.sum() == 0:
            continue
        mean_pred.append(float(probs_positive_class[mask].mean()))
        frac_pos.append(float(y_true_binary[mask].mean()))
        counts.append(int(mask.sum()))
    return {"mean_predicted": mean_pred, "fraction_positive": frac_pos, "counts": counts}


def main():
    le = make_label_encoder()
    class_names = CLASS_NAMES
    n_classes = len(class_names)

    points_tr, faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    points_te, faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    df_idx = df.set_index("key")
    tab_train_df = df_idx.loc[keys_tr].reset_index()
    tab_test_df = df_idx.loc[keys_te].reset_index()
    X_train, scaler, feature_names = build_feature_matrix(tab_train_df)
    X_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)

    # --- voxel / multi-view tensors: reindex to the canonical key order ---
    voxels_te_raw, vlabels_te_raw, vkeys_te_raw = load_aux_split("voxel", "voxels", "test")
    voxels_te, vlabels_te_aligned = reindex_to_canonical(vkeys_te_raw, keys_te, voxels_te_raw, vlabels_te_raw)
    assert (le.transform(vlabels_te_aligned) == y_test).all(), "voxel test labels misaligned after reindex"

    views_te_raw, mlabels_te_raw, mkeys_te_raw = load_aux_split("mv", "views", "test")
    views_te, mlabels_te_aligned = reindex_to_canonical(mkeys_te_raw, keys_te, views_te_raw, mlabels_te_raw)
    assert (le.transform(mlabels_te_aligned) == y_test).all(), "mv test labels misaligned after reindex"

    results = {"class_names": class_names, "model_family": MODEL_FAMILY, "models": {}}
    preds_by_model = {}
    probs_by_model = {}

    # --- LightGBM ---
    bundle = joblib.load(REPORTS_DIR / "LightGBM_tabular.joblib")
    clf = bundle["model"]
    probs = clf.predict_proba(X_test)
    y_pred = np.argmax(probs, axis=1)
    results["models"]["LightGBM_tabular"] = metrics_block(y_test, y_pred, probs, class_names)
    preds_by_model["LightGBM_tabular"] = y_pred
    probs_by_model["LightGBM_tabular"] = probs
    results["feature_importance"] = sorted(
        [{"feature": n, "importance": float(v)} for n, v in zip(feature_names, clf.feature_importances_)],
        key=lambda x: -x["importance"],
    )
    results["lightgbm_calibration"] = {
        cls: calibration_curve_data((y_test == i).astype(int), probs[:, i])
        for i, cls in enumerate(class_names)
    }

    # --- classical ML suite (each with its own fitted scaler, for safety) ---
    for name in CLASSICAL_MODEL_NAMES:
        path = REPORTS_DIR / f"{name}.joblib"
        if not path.exists():
            print(f"skip {name}: no saved model")
            continue
        cbundle = joblib.load(path)
        cclf = cbundle["model"]
        cX_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=cbundle["scaler"])
        probs = cclf.predict_proba(cX_test)
        y_pred = np.argmax(probs, axis=1)
        results["models"][name] = metrics_block(y_test, y_pred, probs, class_names)
        preds_by_model[name] = y_pred
        probs_by_model[name] = probs

    # --- deep nets on points/faces (canonical order already), loaded from
    # the GPU-trained torch_gpu/*.pt artifacts ---
    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    points_te_t = to_t(points_te)
    faces_te_t, neigh_te_t = to_t(faces_te), to_t(neigh_te, torch.long)
    X_test_t = to_t(X_test)
    voxels_te_t = to_t(voxels_te)
    views_te_t = to_t(views_te)

    def batched_forward(model, inputs, batch_size=32):
        """This GPU is shared with the desktop - a single-shot forward
        pass over the whole test set can OOM (especially EdgeConv's O(N^2)
        pairwise distances) even though training's small batches don't."""
        n = inputs[0].shape[0]
        chunks = [model(*[t[s:s + batch_size] for t in inputs]) for s in range(0, n, batch_size)]
        return torch.cat(chunks, dim=0)

    def eval_torch(name, model, inputs):
        model = model.to(DEVICE)
        model.load_state_dict(torch.load(TORCH_REPORTS_DIR / f"{name}.pt", map_location=DEVICE))
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(batched_forward(model, inputs), dim=1).cpu().numpy()
        y_pred = np.argmax(probs, axis=1)
        results["models"][name] = metrics_block(y_test, y_pred, probs, class_names)
        preds_by_model[name] = y_pred
        probs_by_model[name] = probs
        return model

    eval_torch("PointEdgeNet", PointEdgeNet(n_classes), (points_te_t,))
    eval_torch("PointNet", PointNet(n_classes), (points_te_t,))
    eval_torch("PointNet2", PointNet2(n_classes), (points_te_t,))

    eval_torch("MeshFaceNet", MeshFaceNet(n_classes), (faces_te_t, neigh_te_t))
    eval_torch("MeshGAT", MeshGAT(n_classes), (faces_te_t, neigh_te_t))
    eval_torch("FusionNet", FusionNet(X_test.shape[1], n_classes), (faces_te_t, neigh_te_t, X_test_t))

    eval_torch("VoxelCNN", VoxelCNN(n_classes), (voxels_te_t,))
    eval_torch("MVCNN", MVCNN(n_classes), (views_te_t,))

    # --- MetricEmbeddingNet: k-NN in learned embedding space, not softmax -
    # reuses the exact fitted k-NN saved by train_metric_torch.py rather than
    # refitting here, so this matches what elclassify actually serves ---
    metric_path = TORCH_REPORTS_DIR / "MetricEmbeddingNet.pt"
    knn_path = TORCH_REPORTS_DIR / "MetricEmbeddingNet_KNN.joblib"
    if metric_path.exists() and knn_path.exists():
        metric_model = MetricEmbeddingNet(64).to(DEVICE)
        metric_model.load_state_dict(torch.load(metric_path, map_location=DEVICE))
        metric_model.eval()
        with torch.no_grad():
            emb_test = batched_forward(metric_model, (faces_te_t, neigh_te_t)).cpu().numpy()
        knn = joblib.load(knn_path)["knn"]
        probs = knn.predict_proba(emb_test)
        # knn.classes_ may be a subset/reordering of range(n_classes) if a class
        # is missing from a batch - expand to the full n_classes width defensively
        full_probs = np.zeros((probs.shape[0], n_classes))
        full_probs[:, knn.classes_] = probs
        y_pred = np.argmax(full_probs, axis=1)
        results["models"]["MetricEmbeddingNet_KNN"] = metrics_block(y_test, y_pred, full_probs, class_names)
        preds_by_model["MetricEmbeddingNet_KNN"] = y_pred
        probs_by_model["MetricEmbeddingNet_KNN"] = full_probs

    # --- Pset-leakage diagnostic: does the LogisticRegression/SVM_RBF 100%
    # come from genuine Pset signal, or from the Pset "_missing" indicator
    # columns indirectly reconstructing the authoring tool's own class
    # label (the same leakage ifc_class was excluded to avoid)? Re-fit each
    # model three ways: full feature set, no Pset columns at all (values or
    # missing-flags), and Pset values kept but their _missing flags dropped.
    from sklearn.linear_model import LogisticRegression as _LR
    from sklearn.svm import SVC as _SVC

    pset_variant_cols = {
        "full": list(range(len(feature_names))),
        "no_pset": [i for i, n in enumerate(feature_names) if not n.startswith("pset_")],
        "pset_values_no_missing_flags": [
            i for i, n in enumerate(feature_names) if not (n.startswith("pset_") and n.endswith("_missing"))
        ],
    }
    leak_diagnostic = {}
    for model_name, builder in [
        ("LogisticRegression", lambda: _LR(max_iter=2000, random_state=42)),
        ("SVM_RBF", lambda: _SVC(kernel="rbf", C=10, gamma="scale", random_state=42)),
    ]:
        leak_diagnostic[model_name] = {}
        for variant, cols in pset_variant_cols.items():
            m = builder()
            m.fit(X_train[:, cols], y_train)
            acc = float(accuracy_score(y_test, m.predict(X_test[:, cols])))
            leak_diagnostic[model_name][variant] = acc
    results["pset_leak_diagnostic"] = leak_diagnostic

    # --- feature correlation heatmap (numeric features, train split) ---
    numeric_df = tab_train_df[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    corr = numeric_df.corr().fillna(0.0)
    results["feature_correlation"] = {
        "features": list(corr.columns),
        "matrix": corr.values.tolist(),
    }

    # --- per-class geometric diversity (box-plot stats) ---
    diversity_cols = ["geom_obb_length", "geom_obb_width", "geom_obb_height", "geom_aspect_length_width"]
    diversity = {}
    for cls in class_names:
        sub = df[df["label"] == cls]
        diversity[cls] = {}
        for col in diversity_cols:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            if len(vals) == 0:
                continue
            q = vals.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).tolist()
            diversity[cls][col] = {"min": q[0], "q1": q[1], "median": q[2], "q3": q[3], "max": q[4]}
    results["geometric_diversity"] = diversity

    # --- learning curve (LightGBM, fast to retrain at each fraction) ---
    import lightgbm as lgb
    fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    learning_curve = []
    for frac in fractions:
        if frac < 1.0:
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=42)
            sub_idx, _ = next(splitter.split(X_train, y_train))
        else:
            sub_idx = np.arange(len(X_train))
        clf_sub = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15,
            min_child_samples=5, random_state=42, verbosity=-1,
        )
        clf_sub.fit(X_train[sub_idx], y_train[sub_idx])
        acc = accuracy_score(y_test, clf_sub.predict(X_test))
        learning_curve.append({"train_fraction": frac, "n_samples": int(len(sub_idx)), "test_accuracy": float(acc)})
    results["learning_curve"] = learning_curve

    # --- model agreement / disagreement, scoped to the 9 models actually
    # shipped in the app (see report.tex's intro) - a disagreement rate
    # computed across all 19 would be dominated by the weaker excluded
    # architectures and wouldn't describe what a user of the real app
    # experiences when two of its models disagree on an element.
    IN_SCOPE_MODELS = [
        "LightGBM_tabular", "RandomForest", "DecisionTree", "MLP_sklearn",
        "MeshGAT", "MeshFaceNet", "MVCNN",
        "FusionNet", "MetricEmbeddingNet_KNN",
    ]
    model_names = [m for m in IN_SCOPE_MODELS if m in preds_by_model]
    agreement_matrix = []
    for m1 in model_names:
        row = []
        for m2 in model_names:
            agree = float((preds_by_model[m1] == preds_by_model[m2]).mean())
            row.append(agree)
        agreement_matrix.append(row)

    all_agree_mask = np.all(
        [preds_by_model[m] == preds_by_model[model_names[0]] for m in model_names], axis=0
    )
    per_class_disagreement = {}
    for i, cls in enumerate(class_names):
        mask = y_test == i
        if mask.sum() == 0:
            continue
        per_class_disagreement[cls] = float(1 - all_agree_mask[mask].mean())

    results["model_agreement"] = {
        "model_names": model_names,
        "agreement_matrix": agreement_matrix,
        "all_agree_fraction": float(all_agree_mask.mean()),
        "per_class_disagreement_rate": per_class_disagreement,
    }

    # --- t-SNE 2D projection of tabular feature space ---
    X_all = np.concatenate([X_train, X_test], axis=0)
    y_all = np.concatenate([y_train, y_test], axis=0)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, init="pca")
    emb = tsne.fit_transform(X_all)
    results["tsne"] = {
        "x": emb[:, 0].tolist(),
        "y": emb[:, 1].tolist(),
        "label": [class_names[i] for i in y_all.tolist()],
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results))
    print(f"Wrote full evaluation data -> {OUT_PATH}")
    print(f"File size: {OUT_PATH.stat().st_size / 1024:.1f} KB")
    print(f"Models evaluated: {len(results['models'])}")
    print("\n=== summary (sorted by accuracy) ===")
    for name, m in sorted(results["models"].items(), key=lambda kv: -kv[1]["accuracy"]):
        print(f"  {name:25s} acc={m['accuracy']:.4f}  bal_acc={m['balanced_accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  macro_auc={m['macro_roc_auc']:.4f}")


if __name__ == "__main__":
    main()

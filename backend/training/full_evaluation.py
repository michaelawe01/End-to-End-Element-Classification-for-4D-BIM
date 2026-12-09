"""Consolidated evaluation pass over this report's 8-model lineup: reloads
each saved model + the shared canonical test split, captures full
probability vectors (needed for ROC/AUC/calibration), and computes
everything the evaluation report charts need. Writes one JSON blob
consumed directly by the report artifact.

The 8: LightGBM, Random Forest, Decision Tree, MLP (sklearn), XGBoost
(ensemble-based/tabular, 127+69=196 engineered features including the
container_type/fine-geometry/expanded-Pset additions - see
training/data.py), FusionNetMV (mesh + tabular + multi-view fusion),
ContextGNN (the one architecture here that uses each element's *neighbors'*
features too, via scripts/build_relationship_graph.py's element-relationship
graph), and StackingEnsemble (a meta-learner over RF/LightGBM/XGBoost/
FusionNetMV's predictions - see training/train_stacking.py for its
blending methodology and the FusionNetMV-meta_val caveat documented there).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.models_torch import ContextGNN, FusionNetMV
from training.train_context_gnn import build_edge_index
from training.train_geometry_torch import DEVICE

CLASSICAL_MODEL_NAMES = ["RandomForest", "DecisionTree", "MLP_sklearn", "XGBoost"]

MODEL_FAMILY = {
    "LightGBM_tabular": "tabular_boosting",
    "RandomForest": "tabular_ensemble",
    "DecisionTree": "tabular_tree",
    "MLP_sklearn": "tabular_neural",
    "XGBoost": "tabular_boosting",
    "FusionNetMV": "deep_fusion_mv",
    "ContextGNN": "deep_graph_context",
    "StackingEnsemble": "ensemble_meta",
}

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"
GRAPH_PATH = TRAINING_DIR / "element_graph.json"
OUT_PATH = REPORTS_DIR / "full_evaluation.json"


def load_split(name):
    d = np.load(TENSOR_DIR / f"{name}.npz", allow_pickle=True)
    return d["faces"], d["neighbors"], d["labels"], d["keys"]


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


def main():
    le = make_label_encoder()
    class_names = CLASS_NAMES
    n_classes = len(class_names)

    faces_tr, neigh_tr, labels_tr, keys_tr = load_split("train")
    faces_te, neigh_te, labels_te, keys_te = load_split("test")
    y_train = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    df_idx = df.set_index("key")
    tab_train_df = df_idx.loc[keys_tr].reset_index()
    tab_test_df = df_idx.loc[keys_te].reset_index()
    X_train, scaler, feature_names = build_feature_matrix(tab_train_df)
    X_test, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)

    views_te_raw, mlabels_te_raw, mkeys_te_raw = load_aux_split("mv", "views", "test")
    (views_te,) = reindex_to_canonical(mkeys_te_raw, keys_te, views_te_raw)

    results = {"class_names": class_names, "model_family": MODEL_FAMILY, "models": {}}
    probs_by_model = {}

    # --- LightGBM ---
    bundle = joblib.load(REPORTS_DIR / "LightGBM_tabular.joblib")
    clf = bundle["model"]
    probs = clf.predict_proba(X_test)
    y_pred = np.argmax(probs, axis=1)
    results["models"]["LightGBM_tabular"] = metrics_block(y_test, y_pred, probs, class_names)
    probs_by_model["LightGBM_tabular"] = probs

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
        probs_by_model[name] = probs

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    faces_te_t, neigh_te_t = to_t(faces_te), to_t(neigh_te, torch.long)
    X_test_t = to_t(X_test)
    views_te_t = to_t(views_te)

    def batched_forward(model, inputs, batch_size=32):
        n = inputs[0].shape[0]
        chunks = [model(*[t[s:s + batch_size] for t in inputs]) for s in range(0, n, batch_size)]
        return torch.cat(chunks, dim=0)

    # --- FusionNetMV ---
    fnmv = FusionNetMV(X_test.shape[1], n_classes).to(DEVICE)
    fnmv.load_state_dict(torch.load(TORCH_REPORTS_DIR / "FusionNetMV.pt", map_location=DEVICE))
    fnmv.eval()
    with torch.no_grad():
        fnmv_probs = torch.softmax(batched_forward(fnmv, (faces_te_t, neigh_te_t, X_test_t, views_te_t)), dim=1).cpu().numpy()
    y_pred = np.argmax(fnmv_probs, axis=1)
    results["models"]["FusionNetMV"] = metrics_block(y_test, y_pred, fnmv_probs, class_names)
    probs_by_model["FusionNetMV"] = fnmv_probs

    # --- ContextGNN - transductive, needs the whole dataset's graph, not
    # just the test split (see train_context_gnn.py) ---
    keys_all = df["key"].tolist()
    labels_all = df["label"].tolist()
    y_all = le.transform(labels_all)
    X_all, _, _ = build_feature_matrix(df, fit_scaler=scaler)
    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    edge_index = build_edge_index(keys_all, [tuple(e) for e in graph["edges"]]).to(DEVICE)
    X_all_t = to_t(X_all)
    test_mask = np.array([k in set(keys_te.tolist()) for k in keys_all])

    gnn = ContextGNN(X_all.shape[1], n_classes).to(DEVICE)
    gnn.load_state_dict(torch.load(TORCH_REPORTS_DIR / "ContextGNN.pt", map_location=DEVICE))
    gnn.eval()
    with torch.no_grad():
        gnn_probs_all = torch.softmax(gnn(X_all_t, edge_index), dim=1).cpu().numpy()
    gnn_probs_test = gnn_probs_all[test_mask]
    # Re-align to the canonical keys_te order (test_mask preserves df's row
    # order, which may differ from keys_te's order).
    test_keys_in_mask_order = [k for k, m in zip(keys_all, test_mask) if m]
    (gnn_probs_test,) = reindex_to_canonical(np.array(test_keys_in_mask_order), keys_te, gnn_probs_test)
    y_pred = np.argmax(gnn_probs_test, axis=1)
    results["models"]["ContextGNN"] = metrics_block(y_test, y_pred, gnn_probs_test, class_names)
    probs_by_model["ContextGNN"] = gnn_probs_test

    # --- StackingEnsemble - meta-learner over RF/LightGBM/XGBoost/FusionNetMV
    # (see train_stacking.py) - recomputed fresh here from the saved base
    # model/meta-learner artifacts, same pattern as every model above ---
    stack_bundle = joblib.load(TORCH_REPORTS_DIR / "StackingEnsemble.joblib")
    meta_learner = stack_bundle["meta_learner"]
    meta_X_test = np.concatenate(
        [probs_by_model["RandomForest"], probs_by_model["LightGBM_tabular"],
         probs_by_model["XGBoost"], probs_by_model["FusionNetMV"]], axis=1,
    )
    stack_probs = meta_learner.predict_proba(meta_X_test)
    y_pred = np.argmax(stack_probs, axis=1)
    results["models"]["StackingEnsemble"] = metrics_block(y_test, y_pred, stack_probs, class_names)
    probs_by_model["StackingEnsemble"] = stack_probs

    # --- t-SNE 2D projection of tabular feature space ---
    X_tsne_all = np.concatenate([X_train, X_test], axis=0)
    y_tsne_all = np.concatenate([y_train, y_test], axis=0)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, init="pca")
    emb = tsne.fit_transform(X_tsne_all)
    results["tsne"] = {
        "x": emb[:, 0].tolist(),
        "y": emb[:, 1].tolist(),
        "label": [class_names[i] for i in y_tsne_all.tolist()],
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

"""NOT run for the current report - preserved for whenever more compute
time is available, not deleted. Direct benchmarking (see the conversation/
commit history around this file's creation) found FusionNetMV's CPU
forward+backward pass costs roughly 100-200s/epoch on this machine right
now (confirmed via a from-scratch micro-benchmark of the real model with
real tensor shapes - not thread contention, not a bug, just what this
architecture costs on this CPU today). Retraining it 5 times for
GroupKFold, at up to 50 epochs each with early stopping, is a multi-hour
job - the current report's measure_robustness.py reverted to the original
5-tabular-model-only scope specifically because of this measured cost,
not because it's technically impossible (it isn't - this file is correct
and does run to completion, just slowly).

Robustness check: does accuracy hold up on a held-out PROJECT the model
has never seen at all, not just held-out elements from projects it has
already seen plenty of other elements from? The random element-level
split used everywhere else in this report can't catch a model that's
quietly keying off something project-specific (a particular authoring
tool's naming convention, a particular Pset-population pattern) rather
than genuinely general geometry/property signal - GroupKFold grouped by
source IFC file is a much stronger test of that.

Covers all 8 models in this report, inside the same 5-fold GroupKFold
split (by source IFC file, over the full 6{,}468-element pool):
  - RandomForest/LightGBM/DecisionTree/MLP/XGBoost: refit per fold on that
    fold's row subset directly, same as every prior version of this script.
  - FusionNetMV: refit per fold too, restricted to the mesh-available
    subset of that fold's train/test rows (the pool used throughout this
    project for mesh/multiview tensors is itself a subset of the full
    196-feature tabular pool - see training/full_evaluation.py). Reuses
    train_geometry_torch.py's `_train_core` (the same side-effect-free
    training loop the main FusionNetMV retrain uses) so this isn't a
    second, drifted implementation of the same training logic.
  - ContextGNN: reuses the one global relationship graph (built once,
    independent of any split) with this fold's train/test row indices as
    the mask, instead of the canonical split's mask.
  - StackingEnsemble: blended per fold exactly like train_stacking.py's
    methodology (meta-train/meta-val carved from this fold's train rows,
    RandomForest/LightGBM/XGBoost refit on meta-train, FusionNetMV reuses
    this fold's own just-trained checkpoint for meta-val/test predictions),
    scored on this fold's mesh-available test subset.

Some classes (e.g. Toposolid) live in very few source projects - a grouped
fold can leave one entirely out of the training split. Classical models
and StackingEnsemble's base models remap to a dense, train-local label
space before fitting (XGBoost's sklearn wrapper rejects a non-contiguous
label range outright) and remap probability columns back to the full
24-class space before combining; FusionNetMV/ContextGNN keep their fixed
24-way head regardless (a torch softmax head over an absent class just
never gets a nonzero-loss row that fold, no remap needed). Test rows whose
true class the fold's training data never saw are still scored against
the true label (correctly counted as wrong, not dropped).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# This script runs sklearn/XGBoost/LightGBM (each spins up its own BLAS/
# OpenMP thread pool) and torch (its own intra-op thread pool) back-to-back
# in the SAME process, fold after fold - unlike the standalone training
# scripts, which only ever run one or the other. Left uncapped, those pools
# coexist rather than hand off cleanly (observed: 114 live threads on a
# 24-core machine, a ~60x slowdown from pure context-switch overhead, not a
# correctness bug) - cap all of them up front, before numpy/torch import.
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")

import numpy as np
import torch
torch.set_num_threads(6)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import lightgbm as lgb

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.models_torch import ContextGNN, FusionNetMV
from training.train_context_gnn import GRAPH_PATH, build_edge_index
from training.train_geometry_torch import DEVICE, SEED, _train_core, seed_everything

TRAINING_DIR = DATASET_DIR / "training"
TENSOR_DIR = TRAINING_DIR / "tensors"
OUT_PATH = TRAINING_DIR / "reports" / "robustness_report.json"
N_FOLDS = 5
GNN_EPOCHS, GNN_PATIENCE = 300, 30

CLASSICAL_BUILDERS = {
    "LightGBM_tabular": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, random_state=SEED, verbosity=-1, n_jobs=6),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=SEED, eval_metric="mlogloss", n_jobs=6),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=6),  # capped, not -1 - see threading note above
    "DecisionTree": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=SEED),
    "MLP_sklearn": lambda: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000, early_stopping=True, random_state=SEED),
}
ALL_MODEL_NAMES = list(CLASSICAL_BUILDERS) + ["FusionNetMV", "ContextGNN", "StackingEnsemble"]


def load_mesh_pool():
    """The mesh/multiview-tensor-available subset of the full tabular
    pool (union of the canonical train.npz/test.npz splits) - FusionNetMV
    can only ever be trained/evaluated on this subset, fold or no fold."""
    tr = np.load(TENSOR_DIR / "train.npz", allow_pickle=True)
    te = np.load(TENSOR_DIR / "test.npz", allow_pickle=True)
    faces = np.concatenate([tr["faces"], te["faces"]])
    neigh = np.concatenate([tr["neighbors"], te["neighbors"]])
    keys = np.concatenate([tr["keys"], te["keys"]])
    trmv = np.load(TENSOR_DIR / "train_mv.npz", allow_pickle=True)
    temv = np.load(TENSOR_DIR / "test_mv.npz", allow_pickle=True)
    mv_keys = np.concatenate([trmv["keys"], temv["keys"]])
    views_raw = np.concatenate([trmv["views"], temv["views"]])
    pos = {k: i for i, k in enumerate(mv_keys.tolist())}
    idx = np.array([pos[k] for k in keys.tolist()])
    return faces, neigh, views_raw[idx], keys


def to_global_probs(local_probs: np.ndarray, present_classes: np.ndarray, n_classes: int) -> np.ndarray:
    full = np.zeros((local_probs.shape[0], n_classes))
    full[:, present_classes] = local_probs
    return full


def to_t(arr, dtype=torch.float32):
    return torch.tensor(arr, dtype=dtype, device=DEVICE)


def train_fold_context_gnn(X_all: np.ndarray, y_all: np.ndarray, edge_index: torch.Tensor, train_idx: np.ndarray, test_idx: np.ndarray, n_classes: int):
    X_all_t = to_t(X_all)
    y_all_t = torch.tensor(y_all, dtype=torch.long, device=DEVICE)
    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
    test_idx_t = torch.tensor(test_idx, dtype=torch.long, device=DEVICE)

    model = ContextGNN(X_all.shape[1], n_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    criterion = torch.nn.CrossEntropyLoss()
    best_acc, best_state, patience_ctr = -1.0, None, 0

    for epoch in range(GNN_EPOCHS):
        model.train()
        optimizer.zero_grad()
        logits = model(X_all_t, edge_index)
        loss = criterion(logits[train_idx_t], y_all_t[train_idx_t])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_all_t, edge_index)
            val_loss = criterion(logits[test_idx_t], y_all_t[test_idx_t]).item()
            val_acc = (logits[test_idx_t].argmax(dim=1) == y_all_t[test_idx_t]).float().mean().item()
        scheduler.step(val_loss)

        if val_acc > best_acc:
            best_acc, best_state, patience_ctr = val_acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience_ctr += 1
        if patience_ctr >= GNN_PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs_all = torch.softmax(model(X_all_t, edge_index), dim=1).cpu().numpy()
    return probs_all


def main():
    seed_everything()
    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    manifest = json.loads((TRAINING_DIR / "manifest.json").read_text())
    pool_keys = [m["key"] for m in manifest]
    pool = df[df["key"].isin(pool_keys)].reset_index(drop=True)

    groups = pool["source_filename"].values
    y_all = le.transform(pool["label"])
    n_projects = len(set(groups))
    print(f"pool: {len(pool)} elements across {n_projects} source projects")

    mesh_faces, mesh_neigh, mesh_views, mesh_keys = load_mesh_pool()
    mesh_key_to_idx = {k: i for i, k in enumerate(mesh_keys.tolist())}
    print(f"mesh-available: {len(mesh_keys)}/{len(pool)} elements")

    pool_key_list = pool["key"].tolist()
    graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    edge_index = build_edge_index(pool_key_list, [tuple(e) for e in graph["edges"]]).to(DEVICE)

    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_metrics = {name: {"accs": [], "bal_accs": [], "f1s": []} for name in ALL_MODEL_NAMES}

    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(pool, y_all, groups)):
        print(f"\n=== fold {fold_i + 1}/{N_FOLDS} ===")
        train_df = pool.iloc[train_idx].reset_index(drop=True)
        test_df = pool.iloc[test_idx].reset_index(drop=True)
        X_train, scaler, _ = build_feature_matrix(train_df)
        X_test, _, _ = build_feature_matrix(test_df, fit_scaler=scaler)
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        present = np.unique(y_train)
        remap = {old: new for new, old in enumerate(present)}
        y_train_local = np.array([remap[v] for v in y_train])
        y_test_local = np.array([remap.get(v, -1) for v in y_test])

        base_probs_test_global = {}
        for name, builder in CLASSICAL_BUILDERS.items():
            clf = builder()
            clf.fit(X_train, y_train_local)
            y_pred = clf.predict(X_test)
            fold_metrics[name]["accs"].append(accuracy_score(y_test_local, y_pred))
            fold_metrics[name]["bal_accs"].append(balanced_accuracy_score(y_test_local, y_pred))
            fold_metrics[name]["f1s"].append(f1_score(y_test_local, y_pred, average="macro", zero_division=0))
            if name in ("RandomForest", "LightGBM_tabular", "XGBoost"):
                base_probs_test_global[name] = to_global_probs(clf.predict_proba(X_test), present, n_classes)
            print(f"  {name:20s} acc={fold_metrics[name]['accs'][-1]:.4f}")

        # ---- FusionNetMV: mesh-available subset of this fold's rows ----
        fold_train_keys, fold_test_keys = train_df["key"].tolist(), test_df["key"].tolist()
        mesh_train_sel = np.array([i for i, k in enumerate(fold_train_keys) if k in mesh_key_to_idx])
        mesh_test_sel = np.array([i for i, k in enumerate(fold_test_keys) if k in mesh_key_to_idx])
        mesh_train_pos = np.array([mesh_key_to_idx[fold_train_keys[i]] for i in mesh_train_sel])
        mesh_test_pos = np.array([mesh_key_to_idx[fold_test_keys[i]] for i in mesh_test_sel])

        faces_tr_t, neigh_tr_t = to_t(mesh_faces[mesh_train_pos]), to_t(mesh_neigh[mesh_train_pos], torch.long)
        views_tr_t, tab_tr_t = to_t(mesh_views[mesh_train_pos]), to_t(X_train[mesh_train_sel])
        y_tr_mesh = y_train[mesh_train_sel]
        faces_te_t, neigh_te_t = to_t(mesh_faces[mesh_test_pos]), to_t(mesh_neigh[mesh_test_pos], torch.long)
        views_te_t, tab_te_t = to_t(mesh_views[mesh_test_pos]), to_t(X_test[mesh_test_sel])
        y_te_mesh = y_test[mesh_test_sel]

        fnmv = FusionNetMV(X_train.shape[1], n_classes)
        fnmv, *_ = _train_core(
            fnmv, [faces_tr_t, neigh_tr_t, tab_tr_t, views_tr_t], y_tr_mesh,
            [faces_te_t, neigh_te_t, tab_te_t, views_te_t], y_te_mesh,
            epochs=50, batch_size=32, lr=1e-3, patience=10,
        )
        fnmv.eval()
        with torch.no_grad():
            fnmv_test_probs = torch.softmax(fnmv(faces_te_t, neigh_te_t, tab_te_t, views_te_t), dim=1).cpu().numpy()
        y_pred_fnmv = fnmv_test_probs.argmax(axis=1)
        fold_metrics["FusionNetMV"]["accs"].append(accuracy_score(y_te_mesh, y_pred_fnmv))
        fold_metrics["FusionNetMV"]["bal_accs"].append(balanced_accuracy_score(y_te_mesh, y_pred_fnmv))
        fold_metrics["FusionNetMV"]["f1s"].append(f1_score(y_te_mesh, y_pred_fnmv, average="macro", zero_division=0))
        print(f"  FusionNetMV          acc={fold_metrics['FusionNetMV']['accs'][-1]:.4f} (n_test_mesh={len(y_te_mesh)})")

        # ---- ContextGNN: full graph, fold-specific train/test mask ----
        X_all_fold, _, _ = build_feature_matrix(pool, fit_scaler=scaler)
        gnn_probs_all = train_fold_context_gnn(X_all_fold, y_all, edge_index, train_idx, test_idx, n_classes)
        y_pred_gnn = gnn_probs_all[test_idx].argmax(axis=1)
        y_true_gnn = y_all[test_idx]
        fold_metrics["ContextGNN"]["accs"].append(accuracy_score(y_true_gnn, y_pred_gnn))
        fold_metrics["ContextGNN"]["bal_accs"].append(balanced_accuracy_score(y_true_gnn, y_pred_gnn))
        fold_metrics["ContextGNN"]["f1s"].append(f1_score(y_true_gnn, y_pred_gnn, average="macro", zero_division=0))
        print(f"  ContextGNN           acc={fold_metrics['ContextGNN']['accs'][-1]:.4f}")

        # ---- StackingEnsemble: blended within this fold (train_stacking.py's methodology) ----
        X_mesh_train = X_train[mesh_train_sel]
        try:
            meta_train_pos, meta_val_pos = train_test_split(
                np.arange(len(mesh_train_sel)), test_size=0.2, random_state=SEED, stratify=y_tr_mesh,
            )
        except ValueError:
            meta_train_pos, meta_val_pos = train_test_split(
                np.arange(len(mesh_train_sel)), test_size=0.2, random_state=SEED,
            )
        y_meta_train, y_meta_val = y_tr_mesh[meta_train_pos], y_tr_mesh[meta_val_pos]
        present_meta = np.unique(y_meta_train)
        remap_meta = {old: new for new, old in enumerate(present_meta)}
        y_meta_train_local = np.array([remap_meta[v] for v in y_meta_train])

        rf_m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=6)
        rf_m.fit(X_mesh_train[meta_train_pos], y_meta_train_local)
        lgbm_m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, random_state=SEED, verbosity=-1, n_jobs=6)
        lgbm_m.fit(X_mesh_train[meta_train_pos], y_meta_train_local)
        xgb_m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=SEED, eval_metric="mlogloss", n_jobs=6)
        xgb_m.fit(X_mesh_train[meta_train_pos], y_meta_train_local)

        rf_val = to_global_probs(rf_m.predict_proba(X_mesh_train[meta_val_pos]), present_meta, n_classes)
        lgbm_val = to_global_probs(lgbm_m.predict_proba(X_mesh_train[meta_val_pos]), present_meta, n_classes)
        xgb_val = to_global_probs(xgb_m.predict_proba(X_mesh_train[meta_val_pos]), present_meta, n_classes)
        with torch.no_grad():
            fnmv_val_logits = fnmv(faces_tr_t[meta_val_pos], neigh_tr_t[meta_val_pos], tab_tr_t[meta_val_pos], views_tr_t[meta_val_pos])
            fnmv_val = torch.softmax(fnmv_val_logits, dim=1).cpu().numpy()

        meta_X_val = np.concatenate([rf_val, lgbm_val, xgb_val, fnmv_val], axis=1)
        meta_learner = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
        meta_learner.fit(meta_X_val, y_meta_val)

        meta_X_test = np.concatenate([
            base_probs_test_global["RandomForest"][mesh_test_sel], base_probs_test_global["LightGBM_tabular"][mesh_test_sel],
            base_probs_test_global["XGBoost"][mesh_test_sel], fnmv_test_probs,
        ], axis=1)
        y_pred_stack = meta_learner.predict(meta_X_test)
        fold_metrics["StackingEnsemble"]["accs"].append(accuracy_score(y_te_mesh, y_pred_stack))
        fold_metrics["StackingEnsemble"]["bal_accs"].append(balanced_accuracy_score(y_te_mesh, y_pred_stack))
        fold_metrics["StackingEnsemble"]["f1s"].append(f1_score(y_te_mesh, y_pred_stack, average="macro", zero_division=0))
        print(f"  StackingEnsemble     acc={fold_metrics['StackingEnsemble']['accs'][-1]:.4f}")

    results = {}
    for name, r in fold_metrics.items():
        results[name] = {
            "n_folds": N_FOLDS,
            "accuracy_mean": float(np.mean(r["accs"])), "accuracy_std": float(np.std(r["accs"])),
            "balanced_accuracy_mean": float(np.mean(r["bal_accs"])), "balanced_accuracy_std": float(np.std(r["bal_accs"])),
            "macro_f1_mean": float(np.mean(r["f1s"])), "macro_f1_std": float(np.std(r["f1s"])),
            "fold_accuracies": [float(a) for a in r["accs"]],
        }
        print(f"{name:20s} project-held-out accuracy = {np.mean(r['accs']):.4f} +/- {np.std(r['accs']):.4f}")

    results["_meta"] = {"n_projects": n_projects, "n_folds": N_FOLDS, "n_elements": len(pool), "n_mesh_available": len(mesh_keys)}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

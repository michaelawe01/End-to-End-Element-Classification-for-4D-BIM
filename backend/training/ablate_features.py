"""Validates the drop candidates found by analyze_feature_importance.py:
retrains the 5 tabular/classical models with those columns actually
removed (not just scored as unimportant) and compares both the canonical
random-split test accuracy AND held-out-project (GroupKFold) accuracy
against the full 196-feature baseline already on record. A feature list
only gets trimmed for good once removing it is shown to cost nothing on
either axis - this script is that check, not an assumption.

Column removal is done post-hoc here (build the normal 196-feature
matrix, then drop the named columns by index) rather than by editing
training/data.py - keeps this a reversible experiment until the result
justifies actually trimming the production feature set.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import lightgbm as lgb

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES

TRAINING_DIR = DATASET_DIR / "training"
TENSOR_DIR = TRAINING_DIR / "tensors"
REPORTS_DIR = TRAINING_DIR / "reports"
SEED = 42
N_FOLDS = 5

MODEL_BUILDERS = {
    "LightGBM_tabular": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, random_state=SEED, verbosity=-1),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=SEED, eval_metric="mlogloss"),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    "DecisionTree": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=SEED),
    "MLP_sklearn": lambda: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000, early_stopping=True, random_state=SEED),
}

# From full_evaluation.py's last run (printed to console, also in
# report_data.json["models"]) - the full-196-feature baseline this
# ablation is judged against.
BASELINE_RANDOM_SPLIT_ACC = {
    "LightGBM_tabular": 0.9836, "XGBoost": 0.9870, "RandomForest": 0.9818, "DecisionTree": 0.9551, "MLP_sklearn": 0.9663,
}
BASELINE_ROBUSTNESS_ACC = {
    "LightGBM_tabular": 0.6718, "XGBoost": 0.6813, "RandomForest": 0.6762, "DecisionTree": 0.5798, "MLP_sklearn": 0.6213,
}


def drop_columns(X, feature_names, drop_list):
    keep_idx = [i for i, n in enumerate(feature_names) if n not in drop_list]
    return X[:, keep_idx], [feature_names[i] for i in keep_idx]


def main():
    analysis = json.loads((REPORTS_DIR / "feature_importance_analysis.json").read_text(encoding="utf-8"))
    drop_list = set(analysis["drop_candidates"])
    print(f"Validating removal of {len(drop_list)} drop-candidate features.\n")

    le = make_label_encoder()
    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")

    # ---- 1. random-split accuracy, trimmed vs. baseline ----
    # Reuse the EXACT canonical train.npz/test.npz keys - full_evaluation.py's
    # classical-model block trains/evaluates against this same mesh-available-
    # restricted split (not a fresh split of the full tabular pool), and the
    # recorded BASELINE_RANDOM_SPLIT_ACC numbers above come from that run -
    # a fresh split here would compare against a different test set.
    train_npz = np.load(TENSOR_DIR / "train.npz", allow_pickle=True)
    test_npz = np.load(TENSOR_DIR / "test.npz", allow_pickle=True)
    keys_tr, keys_te = train_npz["keys"], test_npz["keys"]
    manifest = json.loads((TRAINING_DIR / "manifest.json").read_text())
    all_keys = set(m["key"] for m in manifest)

    df_idx = df.set_index("key")
    train_df = df_idx.loc[keys_tr].reset_index()
    test_df = df_idx.loc[keys_te].reset_index()
    y_train_full = le.transform(train_df["label"])
    y_test_full = le.transform(test_df["label"])

    X_train_full, scaler, feature_names = build_feature_matrix(train_df)
    X_test_full, _, _ = build_feature_matrix(test_df, fit_scaler=scaler)
    X_train, kept_names = drop_columns(X_train_full, feature_names, drop_list)
    X_test, _ = drop_columns(X_test_full, feature_names, drop_list)
    print(f"Feature matrix: {len(feature_names)} -> {len(kept_names)} columns.\n")
    y_train, y_test = y_train_full, y_test_full

    print("=== Random-split accuracy: full 196 features (baseline) vs. trimmed ===")
    random_split_results = {}
    for name, builder in MODEL_BUILDERS.items():
        clf = builder()
        clf.fit(X_train, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test))
        delta = acc - BASELINE_RANDOM_SPLIT_ACC[name]
        random_split_results[name] = acc
        print(f"  {name:20s} trimmed={acc:.4f}  baseline={BASELINE_RANDOM_SPLIT_ACC[name]:.4f}  delta={delta:+.4f}")

    # ---- 2. held-out-project (GroupKFold) accuracy, trimmed vs. baseline ----
    # This one matches measure_robustness.py's convention instead: the full
    # 6,468-element tabular pool (not the mesh-available-restricted split
    # above), since that's what BASELINE_ROBUSTNESS_ACC was measured against.
    print("\n=== Held-out-project accuracy: full 196 features (baseline) vs. trimmed ===")
    pool = df[df["key"].isin(all_keys)].reset_index(drop=True)
    y_pool = le.transform(pool["label"])
    groups = pool["source_filename"].values
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_accs = {name: [] for name in MODEL_BUILDERS}

    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(pool, y_pool, groups)):
        tr_df, te_df = pool.iloc[tr_idx].reset_index(drop=True), pool.iloc[te_idx].reset_index(drop=True)
        Xtr_full, sc, _ = build_feature_matrix(tr_df)
        Xte_full, _, _ = build_feature_matrix(te_df, fit_scaler=sc)
        Xtr, _ = drop_columns(Xtr_full, feature_names, drop_list)
        Xte, _ = drop_columns(Xte_full, feature_names, drop_list)
        ytr, yte = y_pool[tr_idx], y_pool[te_idx]

        present = np.unique(ytr)
        remap = {old: new for new, old in enumerate(present)}
        ytr_local = np.array([remap[v] for v in ytr])
        yte_local = np.array([remap.get(v, -1) for v in yte])

        for name, builder in MODEL_BUILDERS.items():
            clf = builder()
            clf.fit(Xtr, ytr_local)
            acc = accuracy_score(yte_local, clf.predict(Xte))
            fold_accs[name].append(acc)
        print(f"  fold {fold_i + 1}/{N_FOLDS} done")

    robustness_results = {}
    for name in MODEL_BUILDERS:
        mean_acc = float(np.mean(fold_accs[name]))
        delta = mean_acc - BASELINE_ROBUSTNESS_ACC[name]
        robustness_results[name] = {"mean": mean_acc, "std": float(np.std(fold_accs[name]))}
        print(f"  {name:20s} trimmed={mean_acc:.4f} +/- {np.std(fold_accs[name]):.4f}  baseline={BASELINE_ROBUSTNESS_ACC[name]:.4f}  delta={delta:+.4f}")

    out = {
        "n_dropped": len(drop_list), "dropped_features": sorted(drop_list),
        "n_features_remaining": len(kept_names),
        "random_split": {name: {"trimmed": random_split_results[name], "baseline": BASELINE_RANDOM_SPLIT_ACC[name]} for name in MODEL_BUILDERS},
        "robustness": {name: {"trimmed_mean": robustness_results[name]["mean"], "trimmed_std": robustness_results[name]["std"], "baseline_mean": BASELINE_ROBUSTNESS_ACC[name]} for name in MODEL_BUILDERS},
    }
    (REPORTS_DIR / "feature_ablation_validation.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {REPORTS_DIR / 'feature_ablation_validation.json'}")


if __name__ == "__main__":
    main()

"""Robustness check: does accuracy hold up on a held-out PROJECT the model
has never seen at all, not just held-out elements from projects it has
already seen plenty of other elements from? The random element-level
split used everywhere else in this report can't catch a model that's
quietly keying off something project-specific (a particular authoring
tool's naming convention, a particular Pset-population pattern) rather
than genuinely general geometry/property signal - GroupKFold grouped by
source IFC file is a much stronger test of that.

Scoped to the 10 tabular-input models (LightGBM + the 9 classical ML
models): their features are already fully computed in the Parquet, so a
fold just needs a different row subset. The 9 geometry-input deep nets
would need their mesh/point/voxel/multi-view tensors rebuilt per fold
(each fold has a different train/test partition) - a legitimate several-
times-the-training-cost undertaking, deferred here as future work (see
the report's "scope and limitations" section) rather than attempted
hastily.

Caveat worth flagging in the report: Girder has only 2 distinct source
projects in the labeled data, so a 5-fold grouped split sometimes leaves
it thin or absent in training for some folds - its robustness numbers
should be read with that in mind, not as being on equal footing with
classes spread across 10+ projects (like Roof, with 18).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import lightgbm as lgb

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES

TRAINING_DIR = DATASET_DIR / "training"
OUT_PATH = TRAINING_DIR / "reports" / "robustness_report.json"
N_FOLDS = 5

MODEL_BUILDERS = {
    "LightGBM_tabular": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, random_state=42, verbosity=-1),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42, eval_metric="mlogloss"),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "DecisionTree": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=42),
    "LogisticRegression": lambda: LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    "SVM_RBF": lambda: SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "GaussianNB": lambda: GaussianNB(),
    "MLP_sklearn": lambda: MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000, early_stopping=True, random_state=42),
}


def main():
    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    le = make_label_encoder()

    # same balanced-per-class pool used for the main random split (up to
    # PER_CLASS_CAP/class, see scripts/prepare_training_set.py CHOSEN_CLASSES)
    manifest = json.loads((TRAINING_DIR / "manifest.json").read_text())
    keys = [m["key"] for m in manifest]
    pool = df[df["key"].isin(keys)].reset_index(drop=True)

    groups = pool["source_filename"].values
    y_all = le.transform(pool["label"])
    n_projects = len(set(groups))
    print(f"pool: {len(pool)} elements across {n_projects} source projects")

    gkf = GroupKFold(n_splits=N_FOLDS)
    results = {}

    for name, builder in MODEL_BUILDERS.items():
        fold_accs, fold_bal_accs, fold_f1s = [], [], []
        for fold_i, (train_idx, test_idx) in enumerate(gkf.split(pool, y_all, groups)):
            train_df = pool.iloc[train_idx].reset_index(drop=True)
            test_df = pool.iloc[test_idx].reset_index(drop=True)
            X_train, scaler, _ = build_feature_matrix(train_df)
            X_test, _, _ = build_feature_matrix(test_df, fit_scaler=scaler)
            y_train = le.transform(train_df["label"])
            y_test = le.transform(test_df["label"])

            # Some classes (e.g. Toposolid) live in very few source
            # projects - a grouped fold can leave one entirely out of the
            # training split. Re-map to a dense, train-local label space
            # before fitting: some classifiers (XGBoost's sklearn wrapper)
            # reject a non-contiguous label range outright. Test rows whose
            # true class the fold's training data never saw map to a
            # sentinel (-1) that can't match any prediction - correctly
            # counted as wrong, not dropped or treated as an error.
            present = np.unique(y_train)
            remap = {old: new for new, old in enumerate(present)}
            y_train_local = np.array([remap[v] for v in y_train])
            y_test_local = np.array([remap.get(v, -1) for v in y_test])

            clf = builder()
            clf.fit(X_train, y_train_local)
            y_pred = clf.predict(X_test)

            fold_accs.append(accuracy_score(y_test_local, y_pred))
            fold_bal_accs.append(balanced_accuracy_score(y_test_local, y_pred))
            fold_f1s.append(f1_score(y_test_local, y_pred, average="macro", zero_division=0))

        results[name] = {
            "n_folds": N_FOLDS,
            "accuracy_mean": float(np.mean(fold_accs)), "accuracy_std": float(np.std(fold_accs)),
            "balanced_accuracy_mean": float(np.mean(fold_bal_accs)), "balanced_accuracy_std": float(np.std(fold_bal_accs)),
            "macro_f1_mean": float(np.mean(fold_f1s)), "macro_f1_std": float(np.std(fold_f1s)),
            "fold_accuracies": [float(a) for a in fold_accs],
        }
        print(f"{name:20s} project-held-out accuracy = {np.mean(fold_accs):.4f} +/- {np.std(fold_accs):.4f}")

    results["_meta"] = {"n_projects": n_projects, "n_folds": N_FOLDS, "n_elements": len(pool)}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

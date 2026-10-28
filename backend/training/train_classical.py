"""Trains a broad suite of classical ML models on the same tabular feature
matrix and the same train/test split as everything else, for a direct,
apples-to-apples comparison alongside LightGBM and the geometry nets.

Model choices, briefly:
  - XGBoost: a second gradient-boosting implementation (different tree-
    growth/regularization than LightGBM) - mostly a sanity check that
    "boosting wins" isn't an artifact of one specific library.
  - RandomForest / ExtraTrees: bagging ensembles, a different inductive
    bias than boosting (variance reduction via averaging many trees fit
    on bootstrapped/randomized splits, vs. boosting's sequential error
    correction) - informative if their ranking differs much from LightGBM.
  - DecisionTree: a single unpruned tree - the baseline the ensembles are
    actually improving on; shows how much the ensembling itself buys.
  - LogisticRegression: a genuinely *linear* baseline - tells us whether
    this problem needs nonlinearity at all, or whether the engineered
    features already make classes linearly separable.
  - SVM (RBF kernel): margin-based, a different geometry of decision
    boundary than any tree - the t-SNE plot already showed fairly tight
    per-class clusters, which is exactly the regime SVMs tend to do well in.
  - KNN: instance-based - directly tests "are same-class elements actually
    near each other in feature space," which a tree/boundary-based model
    doesn't test as literally.
  - GaussianNB: a simple probabilistic baseline (assumes feature
    independence, which is definitely violated here - useful as a floor,
    not an expectation).
  - MLPClassifier: a shallow neural net on the tabular features without
    needing TensorFlow - a lightweight complement to TabularMLP/FusionNet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import time

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.evaluate import report_metrics
from training.instrumentation import ResourceMonitor, write_cost_entry

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"

MODEL_BUILDERS = {
    "XGBoost": lambda: XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        random_state=42, eval_metric="mlogloss",
    ),
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1,
    ),
    "ExtraTrees": lambda: ExtraTreesClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1,
    ),
    "DecisionTree": lambda: DecisionTreeClassifier(max_depth=None, min_samples_leaf=2, random_state=42),
    "LogisticRegression": lambda: LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    "SVM_RBF": lambda: SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "GaussianNB": lambda: GaussianNB(),
    "MLP_sklearn": lambda: MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=2000, early_stopping=True,
        random_state=42,
    ),
}


def main():
    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    le = make_label_encoder()

    train_keys = set(np.load(TENSOR_DIR / "train.npz", allow_pickle=True)["keys"].tolist())
    test_keys = set(np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["keys"].tolist())

    train_df = df[df["key"].isin(train_keys)].reset_index(drop=True)
    test_df = df[df["key"].isin(test_keys)].reset_index(drop=True)

    X_train, scaler, feature_names = build_feature_matrix(train_df)
    X_test, _, _ = build_feature_matrix(test_df, fit_scaler=scaler)
    y_train = le.transform(train_df["label"])
    y_test = le.transform(test_df["label"])

    print(f"train: {len(X_train)}  test: {len(X_test)}  features: {X_train.shape[1]}\n")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, builder in MODEL_BUILDERS.items():
        clf = builder()
        monitor = ResourceMonitor().start()
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        training_time_s = time.perf_counter() - t0
        resource_stats = monitor.stop()

        y_pred = clf.predict(X_test)
        result = report_metrics(y_test, y_pred, CLASS_NAMES, name, REPORTS_DIR)
        summary.append((name, result["accuracy"], result["balanced_accuracy"]))
        joblib.dump({"model": clf, "scaler": scaler, "feature_names": feature_names}, REPORTS_DIR / f"{name}.joblib")
        write_cost_entry(
            name, training_time_s=training_time_s, n_train_samples=len(X_train),
            time_per_sample_ms=1000 * training_time_s / len(X_train), **resource_stats,
        )

    print("\n=== summary (sorted by accuracy) ===")
    for name, acc, bal_acc in sorted(summary, key=lambda x: -x[1]):
        print(f"  {name:20s} accuracy={acc:.4f}  balanced_accuracy={bal_acc:.4f}")


if __name__ == "__main__":
    main()

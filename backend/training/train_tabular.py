"""Trains the tabular baseline (LightGBM gradient-boosted trees) on the
engineered Parquet features. Uses the same train/test split (by element
key) as the geometry tensors, so results are directly comparable to
PointEdgeNet/MeshFaceNet/FusionNet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

import numpy as np
import lightgbm as lgb

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.evaluate import report_metrics
from training.instrumentation import ResourceMonitor, write_cost_entry

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"


def main():
    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    le = make_label_encoder()

    train_keys = set(np.load(TENSOR_DIR / "train.npz", allow_pickle=True)["keys"].tolist())
    test_keys = set(np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["keys"].tolist())

    train_df = df[df["key"].isin(train_keys)].reset_index(drop=True)
    test_df = df[df["key"].isin(test_keys)].reset_index(drop=True)
    print(f"train: {len(train_df)}  test: {len(test_df)}")

    X_train, scaler, feature_names = build_feature_matrix(train_df)
    X_test, _, _ = build_feature_matrix(test_df, fit_scaler=scaler)
    y_train = le.transform(train_df["label"])
    y_test = le.transform(test_df["label"])

    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=5,
        random_state=42,
        verbosity=-1,
    )
    monitor = ResourceMonitor().start()
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    training_time_s = time.perf_counter() - t0
    resource_stats = monitor.stop()
    write_cost_entry(
        "LightGBM_tabular", training_time_s=training_time_s, n_train_samples=len(X_train),
        time_per_sample_ms=1000 * training_time_s / len(X_train), **resource_stats,
    )

    y_pred = clf.predict(X_test)

    report_metrics(y_test, y_pred, CLASS_NAMES, "LightGBM_tabular", REPORTS_DIR)

    importances = sorted(zip(feature_names, clf.feature_importances_), key=lambda x: -x[1])
    print("\nTop 15 feature importances:")
    for name, imp in importances[:15]:
        print(f"  {name}: {imp}")

    import joblib
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler, "feature_names": feature_names}, REPORTS_DIR / "LightGBM_tabular.joblib")


if __name__ == "__main__":
    main()

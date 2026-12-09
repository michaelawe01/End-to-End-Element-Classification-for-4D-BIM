"""Writes reports/shared_tabular_scaler.joblib - the scaler + feature_names
bundle elclassify's predictor.py loads for any model whose tabular branch
isn't bundled with its own joblib (FusionNet/FusionNetMV/ContextGNN/
StackingEnsemble; the 5 tabular/classical models each carry their own
scaler inside their own .joblib instead).

There's nothing distinct to "fit" here: every one of this project's models
calls build_feature_matrix() on the identical canonical train split, so
every model's own fitted StandardScaler is already numerically identical
(same mean_/scale_, same feature_names, same column order) - verified
directly via np.allclose across 2 independently-trained models' scalers.
This script just picks one (XGBoost's, arbitrarily - any would do) and
saves it under a name that isn't tied to a single model, so elclassify
doesn't have to special-case "whichever model happens to also be tabular."

Re-run this after any retrain that changes the feature set (column count,
order, or the train split itself) - a stale shared scaler silently
mis-scales every geometry-fusion model's tabular branch without erroring.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib

from app.config import DATASET_DIR

REPORTS_DIR = DATASET_DIR / "training" / "reports"
SOURCE_BUNDLE = REPORTS_DIR / "XGBoost.joblib"
OUT_PATH = REPORTS_DIR / "shared_tabular_scaler.joblib"


def main():
    bundle = joblib.load(SOURCE_BUNDLE)
    joblib.dump({"scaler": bundle["scaler"], "feature_names": bundle["feature_names"]}, OUT_PATH)
    print(f"Wrote {OUT_PATH} ({len(bundle['feature_names'])} features, sourced from {SOURCE_BUNDLE.name}'s scaler)")


if __name__ == "__main__":
    main()

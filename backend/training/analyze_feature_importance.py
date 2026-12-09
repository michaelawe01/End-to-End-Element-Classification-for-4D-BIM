"""Aggregates permutation importance (architecture_report.json, computed
for all 196 features x the 5 tabular/classical models by
measure_architecture_report.py) across models to answer a question no
single model's top-15 chart can: which features are helping *no* model,
not just "not this model's favorite 15"?

A feature is flagged as a drop candidate only if its importance_mean is
at or below the drop threshold in *every one* of the 5 models - a single
model finding a feature useless isn't enough (different model families
lean on different signal; a feature useless for a single decision tree
might still matter to a boosted ensemble's residual fitting), but all 5
agreeing is a much stronger, model-family-independent signal.

Writes feature_importance_analysis.json: per-feature mean/min/max
importance across the 5 models, and the resulting drop-candidate list,
for training/data.py's feature lists to be trimmed against once validated
by an actual ablation retrain (scripts this file does NOT run itself).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.config import DATASET_DIR

REPORTS_DIR = DATASET_DIR / "training" / "reports"
OUT_PATH = REPORTS_DIR / "feature_importance_analysis.json"

CLASSICAL_MODELS = ["LightGBM_tabular", "RandomForest", "DecisionTree", "MLP_sklearn", "XGBoost"]
DROP_THRESHOLD = 0.0  # importance_mean <= this counts as "shuffling doesn't hurt"


def main():
    arch = json.loads((REPORTS_DIR / "architecture_report.json").read_text(encoding="utf-8"))
    perm = arch["permutation_importance"]

    per_feature = {}
    for model in CLASSICAL_MODELS:
        for row in perm[model]:
            per_feature.setdefault(row["feature"], {})[model] = row["importance_mean"]

    n_features = len(per_feature)
    n_models = len(CLASSICAL_MODELS)
    rows = []
    for feature, by_model in per_feature.items():
        values = [by_model.get(m, 0.0) for m in CLASSICAL_MODELS]
        n_below = sum(1 for v in values if v <= DROP_THRESHOLD)
        rows.append({
            "feature": feature,
            "by_model": by_model,
            "mean_across_models": float(np.mean(values)),
            "max_across_models": float(np.max(values)),
            "min_across_models": float(np.min(values)),
            "n_models_at_or_below_zero": n_below,
            "unanimous_drop_candidate": n_below == n_models,
        })

    rows.sort(key=lambda r: r["mean_across_models"])
    drop_candidates = [r["feature"] for r in rows if r["unanimous_drop_candidate"]]

    print(f"{n_features} features scored across {n_models} models.")
    print(f"{len(drop_candidates)} features are at-or-below-zero importance in ALL {n_models} models:\n")
    for r in rows:
        if r["unanimous_drop_candidate"]:
            vals = ", ".join(f"{m.split('_')[0]}={r['by_model'].get(m, 0.0):+.4f}" for m in CLASSICAL_MODELS)
            print(f"  {r['feature']:50s} mean={r['mean_across_models']:+.5f}  ({vals})")

    print(f"\nBottom 15 by mean importance (for context, not all are unanimous drop candidates):")
    for r in rows[:15]:
        print(f"  {r['feature']:50s} mean={r['mean_across_models']:+.5f}  max={r['max_across_models']:+.5f}  n_below_zero={r['n_models_at_or_below_zero']}/{n_models}")

    OUT_PATH.write_text(json.dumps({
        "n_features": n_features, "n_models": n_models, "models": CLASSICAL_MODELS,
        "drop_threshold": DROP_THRESHOLD, "drop_candidates": drop_candidates,
        "per_feature": rows,
    }))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

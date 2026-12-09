"""Data-evaluation artifacts for the report: a features excerpt (one
sampled element per qualifying class, showing a slice of the raw extracted
fields alongside the corresponding engineered/scaled feature vector), and
the real ground-truth class balance across every target class the
BuvisDataExtractor app supports - including the ones excluded from training (see
scripts/prepare_training_set.py CHOSEN_CLASSES for the curated list and
why some classes aren't on it)."""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from app.config import DATASET_DIR, DB_PATH
from training.data import CLASS_NAMES, build_feature_matrix, load_tabular_frame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from prepare_training_set import PER_CLASS_CAP  # noqa: E402

TRAINING_DIR = DATASET_DIR / "training"
OUT_PATH = TRAINING_DIR / "reports" / "data_evaluation.json"

# Fixed by build_geometry_tensors.py's canonical train/test split (used by
# every deep net and LightGBM/classical model alike) - kept in sync here by
# hand since that's a standalone CLI script with no shared constants module.
SPLIT_SEED = 42
SPLIT_TEST_SIZE = 0.2

# a representative, readable slice - not all 129 columns (the raw fields
# a person would actually look at first) plus a slice of the engineered
# vector (which is what the models actually see, post-scaling)
RAW_EXCERPT_COLS = [
    "ifc_class", "name", "geom_vertex_count", "geom_surface_area", "geom_volume",
    "geom_obb_length", "geom_obb_width", "geom_obb_height", "geom_shape_type", "geom_orientation",
    "qto_length", "qto_width", "storey_name", "storey_elevation", "psets_json",
]
ENGINEERED_EXCERPT_N = 20


def main():
    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    sample = pd.concat([df[df["label"] == c].sample(1, random_state=1) for c in CLASS_NAMES]).reset_index(drop=True)
    X, scaler, feature_names = build_feature_matrix(sample)

    features_excerpt = {
        "total_engineered_features": len(feature_names),
        "engineered_feature_names": feature_names,
        "rows": [],
    }
    for i, row in sample.iterrows():
        raw = {}
        for col in RAW_EXCERPT_COLS:
            val = row.get(col)
            if isinstance(val, str) and len(val) > 160:
                val = val[:160] + "..."
            raw[col] = None if pd.isna(val) else val
        engineered = {name: float(val) for name, val in list(zip(feature_names, X[i]))[:ENGINEERED_EXCERPT_N]}
        features_excerpt["rows"].append({"label": row["label"], "raw": raw, "engineered_excerpt": engineered})

    # real ground-truth label counts across every target class (from the
    # live SQLite class_budget table, not the post-balancing training set)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT class_name, current_count FROM class_budget ORDER BY current_count DESC")
    class_balance = [{"class_name": name, "labeled_count": count} for name, count in cur.fetchall()]
    conn.close()

    qualifying = set(CLASS_NAMES)
    for entry in class_balance:
        entry["used_in_training"] = entry["class_name"] in qualifying

    # The actual per-class row counts in the real training set (df, loaded
    # above) - i.e. after prepare_training_set.py's up-to-PER_CLASS_CAP
    # sampling was applied, not the raw ground-truth counts in class_balance
    # above. This is "how much data was actually used to train each class".
    training_set_class_counts = [
        {"class_name": name, "training_rows": int(count)}
        for name, count in df["label"].value_counts().items()
    ]
    training_set_class_counts.sort(key=lambda r: -r["training_rows"])

    # Dataset provenance for the report: every source IFC model the training
    # set was pooled from, and the canonical element-level train/test split
    # (same split every deep net and LightGBM/classical model trains against -
    # see build_geometry_tensors.py's train_test_split call). train.npz/
    # test.npz hold fewer rows than the full tabular frame because a small
    # number of manifest entries have missing/empty stored geometry and get
    # skipped there - df (loaded above) is the full pre-split pool.
    source_model_counts = (
        df["source_filename"].value_counts().rename_axis("source_filename").reset_index(name="element_count")
    )
    source_models = [
        {"source_filename": row["source_filename"], "element_count": int(row["element_count"])}
        for _, row in source_model_counts.iterrows()
    ]

    train_npz = np.load(TRAINING_DIR / "tensors" / "train.npz", allow_pickle=True)
    test_npz = np.load(TRAINING_DIR / "tensors" / "test.npz", allow_pickle=True)
    dataset_stats = {
        "total_samples": int(len(df)),
        "total_source_models": int(df["source_filename"].nunique()),
        "source_models": source_models,
        "train_count": int(len(train_npz["keys"])),
        "test_count": int(len(test_npz["keys"])),
        "split_seed": SPLIT_SEED,
        "split_test_size": SPLIT_TEST_SIZE,
        "split_stratified_by": "label",
        "split_level": "element",
    }

    results = {
        "features_excerpt": features_excerpt,
        "class_balance": class_balance,
        "training_target_per_class": PER_CLASS_CAP,
        "qualifying_classes": CLASS_NAMES,
        "training_set_class_counts": training_set_class_counts,
        "dataset_stats": dataset_stats,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=None), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

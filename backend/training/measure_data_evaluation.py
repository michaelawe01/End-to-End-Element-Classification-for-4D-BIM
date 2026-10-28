"""Data-evaluation artifacts for the report: a features excerpt (one
sampled element per qualifying class, showing a slice of the raw extracted
fields alongside the corresponding engineered/scaled feature vector), and
the real ground-truth class balance across every target class the
buvisdata app supports - including the 7 that never reached the 100/class
target and were excluded from training, which is the actual reason this
project trains on 12 classes rather than 19.
"""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app.config import DATASET_DIR, DB_PATH
from training.data import CLASS_NAMES, build_feature_matrix, load_tabular_frame

TRAINING_DIR = DATASET_DIR / "training"
OUT_PATH = TRAINING_DIR / "reports" / "data_evaluation.json"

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

    results = {
        "features_excerpt": features_excerpt,
        "class_balance": class_balance,
        "training_target_per_class": 100,
        "qualifying_classes": CLASS_NAMES,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=None), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

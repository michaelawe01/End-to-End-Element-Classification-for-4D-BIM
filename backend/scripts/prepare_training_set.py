"""Builds the clean, balanced training manifest: up to PER_CLASS samples per
qualifying class (classes that reached the 100-datapoint target), dropping
classes that never got there (Pier, Pier cap, Footing, Foundation,
Finishing, Others, Bad). If any qualifying class currently has fewer than
PER_CLASS (e.g. the budget count had drifted from ground truth, or more
elements were reclassified away since), every class is capped to the
current minimum instead of failing outright, so a balanced set is always
produced - just re-run this script after classifying a few more to get back
to the full target. Produces:
  - data/dataset/training/tabular.parquet   (flat feature table, all classes)
  - data/dataset/training/manifest.json     (key -> npz path, for geometry prep)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app import storage
from app.config import DATASET_DIR
from app.storage import write_versioned_parquet

QUALIFYING_CLASSES = [
    "Beam", "Column", "Door", "Furniture", "Girder", "Pile", "Pile cap",
    "Roof", "Slab", "Stairs", "Wall", "Window",
]
TARGET_PER_CLASS = 100
OUT_DIR = DATASET_DIR / "training"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = storage.list_labels()
    by_class: dict[str, list] = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)

    available = {cls: len(by_class.get(cls, [])) for cls in QUALIFYING_CLASSES}
    per_class = min(TARGET_PER_CLASS, *available.values()) if available else 0
    short = {cls: n for cls, n in available.items() if n < TARGET_PER_CLASS}
    if short:
        print(f"NOTE: using {per_class}/class (floor), not the full {TARGET_PER_CLASS} - these classes are short:")
        for cls, n in short.items():
            print(f"  {cls}: {n}/{TARGET_PER_CLASS} (needs {TARGET_PER_CLASS - n} more)")
        print()

    selected = []
    for cls in QUALIFYING_CLASSES:
        candidates = by_class.get(cls, [])
        # Deterministic selection (stable across reruns even as more accrue).
        candidates = sorted(candidates, key=lambda r: r["key"])[:per_class]
        selected.extend(candidates)
        print(f"{cls}: {len(candidates)} selected")

    df = pd.DataFrame(selected)
    versioned_path = write_versioned_parquet(df, OUT_DIR / "tabular.parquet")
    print(f"\nWrote {len(df)} rows x {len(df.columns)} columns -> {versioned_path}")
    print(f"(also refreshed convenience copy -> {OUT_DIR / 'tabular.parquet'})")

    manifest = [
        {"key": r["key"], "label": r["label"], "geometry_npz_path": r["geometry_npz_path"]}
        for r in selected
    ]
    timestamp_suffix = versioned_path.stem.split("tabular_")[-1]
    manifest_versioned_path = OUT_DIR / f"manifest_{timestamp_suffix}.json"
    manifest_versioned_path.write_text(json.dumps(manifest, indent=2))
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest ({len(manifest)} entries) -> {manifest_versioned_path}")


if __name__ == "__main__":
    main()

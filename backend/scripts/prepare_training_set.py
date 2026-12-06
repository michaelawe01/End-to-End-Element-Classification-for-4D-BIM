"""Builds the clean, balanced training manifest.

Trains on an explicit, curated class list (CHOSEN_CLASSES below) rather
than dynamically discovering "whatever's in class_budget". The project has
accrued several legacy/junk classes over time (Bad, Cover Plate, Finishing,
Foundation, Others, Road Tar, Steel Hanger, Steel Plate) that were never
meant to ship as model outputs - listing the trained-on classes explicitly
excludes them from this run without touching their underlying labeled data
or deleting them from the app (they stay fully intact in class_budget /
labels.jsonl, just unused here).

Each chosen class is capped independently at PER_CLASS_CAP, picked at
random (not sorted-by-key) with a fixed seed for reproducibility across
reruns. A class with fewer than PER_CLASS_CAP labeled rows just uses
everything it has - there's nothing to subsample in that case.

Produces:
  - data/dataset/training/tabular.parquet   (flat feature table, all classes)
  - data/dataset/training/manifest.json     (key -> npz path, for geometry prep)
  - data/dataset/training/class_names.json  (the exact, alphabetically-sorted
    class list this run trained on - the single source of truth every
    downstream training script and elclassify's predictor read from, see
    training/data.py CLASS_NAMES)
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from app import storage
from app.config import DATASET_DIR
from app.storage import write_versioned_parquet

# The curated set of classes this project ships model predictions for.
# Everything else currently in class_budget (Bad, Cover Plate, Finishing,
# Foundation, Others, Road Tar, Steel Hanger, Steel Plate) keeps its
# labeled data in the app but is excluded from training.
CHOSEN_CLASSES = [
    "Door", "Window", "Wall", "Slab", "Beam", "Column", "Pile", "Pile cap",
    "Pier", "Girder", "Stairs", "Furniture", "Roof", "Pier cap", "Footing",
    "Railing", "Abutement", "Toposolid", "Bearing", "Post", "Fixtures",
    "Electrical", "Plumbing", "Solar",
]
PER_CLASS_CAP = 300
RANDOM_SEED = 0
OUT_DIR = DATASET_DIR / "training"


def sample_class_rows(candidates: list[dict], cap: int, rng: random.Random) -> list[dict]:
    """Up to `cap` randomly chosen rows for one class - all of them if
    there are fewer than `cap` available (nothing to subsample then)."""
    if len(candidates) <= cap:
        return candidates
    return rng.sample(candidates, cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=RANDOM_SEED,
        help=f"Random seed for per-class sampling, default {RANDOM_SEED}",
    )
    parser.add_argument(
        "--per-class-cap", type=int, default=PER_CLASS_CAP,
        help=f"Max rows randomly sampled per class, default {PER_CLASS_CAP}",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = storage.list_labels()
    by_class: dict[str, list] = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)

    rng = random.Random(args.seed)
    selected = []
    missing = []
    for cls in CHOSEN_CLASSES:
        candidates = by_class.get(cls, [])
        if not candidates:
            missing.append(cls)
            continue
        chosen = sample_class_rows(candidates, args.per_class_cap, rng)
        selected.extend(chosen)
        note = "(all available)" if len(candidates) <= args.per_class_cap else "(random sample)"
        print(f"{cls}: {len(chosen)}/{len(candidates)} selected {note}")

    if missing:
        print(f"\nWARNING: no labeled data at all for: {', '.join(missing)} - excluded from this run.")

    qualifying_classes = sorted({r["label"] for r in selected})
    if not qualifying_classes:
        print("\nNone of the chosen classes have any labeled data - nothing to prepare.")
        sys.exit(1)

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

    (OUT_DIR / "class_names.json").write_text(json.dumps(qualifying_classes, indent=2))
    print(f"Wrote class list ({len(qualifying_classes)} classes) -> {OUT_DIR / 'class_names.json'}")


if __name__ == "__main__":
    main()

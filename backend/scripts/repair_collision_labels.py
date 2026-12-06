"""One-off repair for label records at risk from the case-insensitive
filename collision bug (now fixed in app/storage.py / app/feature_cache.py -
NPZ files used to be named directly after the element's GlobalId, which is
case-sensitive, while Windows' filesystem isn't; two elements whose
GlobalIds differed only in case could silently overwrite each other's
geometry file). Re-extracts every currently-labeled element that shares a
case-folded GlobalId with another element in the same model, and replaces
its label record + NPZ in place (now written under the fixed, hash-based
filename) - same label, no reclassification needed.

Run standalone (backend NOT serving traffic at the same time, to avoid a
duplicate concurrent warm pass):
    venv\\Scripts\\python.exe scripts\\repair_collision_labels.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db, feature_cache, ingest, storage  # noqa: E402


def find_at_risk_records() -> dict[int, list[dict]]:
    con = sqlite3.connect(db.DB_PATH)
    models = {mid: filename for mid, filename in con.execute("SELECT id, filename FROM models")}

    with open(storage.LABELS_JSONL, encoding="utf-8") as f:
        all_records = [json.loads(line) for line in f if line.strip()]
    by_key = {}
    for r in all_records:
        by_key[r["key"]] = r
    current_labels = list(by_key.values())

    by_model_labels: dict[int, list[dict]] = defaultdict(list)
    for r in current_labels:
        mid = r.get("model_id")
        if mid is not None:
            by_model_labels[mid].append(r)

    at_risk_by_model: dict[int, list[dict]] = {}
    for mid, recs in by_model_labels.items():
        if mid not in models:
            continue
        all_gids = [gid for (gid,) in con.execute("SELECT global_id FROM elements WHERE model_id=?", (mid,))]
        by_lower: dict[str, list[str]] = defaultdict(list)
        for gid in all_gids:
            by_lower[gid.lower()].append(gid)
        colliding = {gid for group in by_lower.values() if len(group) > 1 for gid in group}
        affected = [r for r in recs if r["global_id"] in colliding]
        if affected:
            at_risk_by_model[mid] = affected

    con.close()
    return at_risk_by_model


def main():
    by_model = find_at_risk_records()
    total = sum(len(v) for v in by_model.values())
    print(f"Found {total} at-risk label records across {len(by_model)} models.")

    total_fixed = 0
    total_failed = 0
    for i, (model_id, records) in enumerate(by_model.items(), 1):
        model = db.get_model(model_id)
        if not model:
            print(f"  model {model_id}: not found in DB, skipping {len(records)} records")
            continue

        print(f"\n[{i}/{len(by_model)}] Model {model_id} ({model['original_name']}): {len(records)} records to repair")
        try:
            ingest.ensure_session_loaded(model)
        except FileNotFoundError as e:
            print(f"  source file missing, skipping: {e}")
            continue

        print("  waiting for fresh warm+extract pass to complete...", end="", flush=True)
        waited = 0
        while not db.is_model_cache_complete(model_id) and waited < 1800:
            time.sleep(3)
            waited += 3
            print(".", end="", flush=True)
        print()
        if not db.is_model_cache_complete(model_id):
            print(f"  WARNING: cache not marked complete after {waited}s, proceeding anyway")

        model_fixed = 0
        model_failed = 0
        for r in records:
            gid = r["global_id"]
            cached = feature_cache.get(model_id, gid)
            if cached is None:
                model_failed += 1
                continue
            tabular = dict(cached["tabular"])
            tabular["label"] = r["label"]
            npz_path = storage.write_geometry_npz(model["filename"], gid, cached["geometry_arrays"])
            storage.append_label_record(model_id, model["filename"], gid, r["label"], tabular, npz_path)
            model_fixed += 1

        print(f"  repaired {model_fixed}, failed {model_failed}")
        total_fixed += model_fixed
        total_failed += model_failed

    print(f"\nTotal repaired: {total_fixed}, still failing: {total_failed}")


if __name__ == "__main__":
    main()

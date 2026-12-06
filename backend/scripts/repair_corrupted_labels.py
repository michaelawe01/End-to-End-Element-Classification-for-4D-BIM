"""One-off repair for label records whose geometry got corrupted by a
since-reverted bug (stdout-suppression wrapping around the native geometry
iterator silently zeroed out every shape's vertex/face data for a handful of
models, warmed between 2026-11-04T18:45 and 19:05). Re-extracts affected
elements with the fixed code and replaces their label record + NPZ in place,
keeping the same label/classified_at history - no reclassification needed.

Run standalone (backend NOT serving traffic for these models at the same
time, to avoid a duplicate concurrent warm pass):
    venv\\Scripts\\python.exe scripts\\repair_corrupted_labels.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db, feature_cache, ingest, storage  # noqa: E402

AFFECTED_MODEL_IDS = [4, 158, 159, 160, 161, 162, 163]


def main():
    with open(storage.LABELS_JSONL, encoding="utf-8") as f:
        all_records = [json.loads(line) for line in f if line.strip()]
    by_key = {}
    for r in all_records:
        by_key[r["key"]] = r

    corrupted = [
        r for r in by_key.values()
        if r.get("model_id") in AFFECTED_MODEL_IDS and r.get("geom_vertex_count") is None
    ]
    print(f"Found {len(corrupted)} corrupted label records across {len(AFFECTED_MODEL_IDS)} models.")

    by_model: dict[int, list[dict]] = {}
    for r in corrupted:
        by_model.setdefault(r["model_id"], []).append(r)

    total_fixed = 0
    total_failed = 0
    for model_id, records in by_model.items():
        model = db.get_model(model_id)
        if not model:
            print(f"  model {model_id}: not found in DB, skipping {len(records)} records")
            continue

        print(f"\nModel {model_id} ({model['original_name']}): {len(records)} records to repair")
        try:
            ingest.ensure_session_loaded(model)
        except FileNotFoundError as e:
            print(f"  source file missing, skipping: {e}")
            continue

        total_elements = model["element_count"]
        print("  waiting for fresh warm+extract pass to complete...", end="", flush=True)
        waited = 0
        while not db.is_model_cache_complete(model_id) and waited < 1800:
            time.sleep(3)
            waited += 3
            print(".", end="", flush=True)
        print()
        if not db.is_model_cache_complete(model_id):
            print(f"  WARNING: cache not marked complete after {waited}s, proceeding anyway "
                  f"(cached: {db.count_feature_cache(model_id)}/{total_elements})")

        for r in records:
            gid = r["global_id"]
            cached = feature_cache.get(model_id, gid)
            if cached is None or cached["tabular"].get("geom_vertex_count") is None:
                print(f"    {gid}: still no valid geometry after re-extraction, leaving as-is")
                total_failed += 1
                continue

            tabular = dict(cached["tabular"])
            tabular["label"] = r["label"]
            npz_path = storage.write_geometry_npz(model["filename"], gid, cached["geometry_arrays"])
            storage.append_label_record(
                model_id, model["filename"], gid, r["label"], tabular, npz_path
            )
            total_fixed += 1

        print(f"  done: {sum(1 for r in records if r['global_id'])} processed")

    print(f"\nTotal repaired: {total_fixed}, still failing: {total_failed}")


if __name__ == "__main__":
    main()

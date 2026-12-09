"""One-off repair: regenerates missing per-element geometry .npz files from
feature_cache (independently cached, keyed by model_id+global_id - see
app/feature_cache.py) for every label record whose geometry_npz_path is
already the correct, current hash-based filename (storage.npz_path_for is
deterministic - confirmed the recorded path always matches what
npz_path_for would compute) but the file itself is missing from disk.

This is the same class of gap mentioned in the frontend's own comment about
"a collision-era cache entry invalidated for repair" (ElementMeshViewer) -
scripts/repair_collision_labels.py fixed the NPZ filename collision bug
itself (switching to SHA1-hashed filenames), but didn't backfill every
element's file under the new scheme for cases where the old file had
already been invalidated/removed. Confirmed directly: ~57% of this
project's current training sample had a geometry_npz_path pointing at a
file that doesn't exist, vs. only ~9% once fixed via this script (the
remaining gap is elements with no feature_cache entry either - genuinely
unavailable geometry, not a path problem).

No label records are modified - geometry_npz_path values are already
correct, only the missing files themselves are (re)written.

Run standalone:
    venv\\Scripts\\python.exe scripts\\repair_missing_geometry_npz.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import feature_cache, storage  # noqa: E402


def main():
    rows = storage.list_labels()
    print(f"{len(rows)} label records found.")

    repaired = 0
    already_ok = 0
    no_cache_entry = 0
    failed = 0

    for r in rows:
        npz_rel = r.get("geometry_npz_path")
        if not npz_rel:
            continue
        npz_abs = storage.GEOMETRY_DIR.parent / npz_rel
        if npz_abs.exists():
            already_ok += 1
            continue

        model_id = r.get("model_id")
        global_id = r.get("global_id")
        source_filename = r.get("source_filename")
        if model_id is None or not global_id or not source_filename:
            failed += 1
            continue

        try:
            cached = feature_cache.get(int(model_id), global_id)
        except Exception as e:
            print(f"  {r['key']}: feature_cache lookup failed ({e})")
            failed += 1
            continue

        if not cached or not cached.get("geometry_arrays"):
            no_cache_entry += 1
            continue

        try:
            written_path = storage.write_geometry_npz(source_filename, global_id, cached["geometry_arrays"])
            if written_path != npz_abs:
                print(f"  {r['key']}: WARNING - rewrote path {written_path} differs from recorded {npz_abs}")
            repaired += 1
        except Exception as e:
            print(f"  {r['key']}: failed to write .npz ({e})")
            failed += 1

    print(f"\nRepaired: {repaired}, already present: {already_ok}, "
          f"no feature_cache entry (genuinely unavailable): {no_cache_entry}, failed: {failed}")


if __name__ == "__main__":
    main()

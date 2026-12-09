"""One-off scan: finds standard Pset_* properties occurring often enough in
the live labeled dataset to be worth adding as engineered features, beyond
training/data.py's current curated PSET_BOOL_KEYS/PSET_NUMERIC_KEYS lists.

Mirrors the exclusion rules already documented in training/data.py's module
docstring: only standard "Pset_"-namespaced properties (Revit's generic
"Other.*"/"Identity Data.*"/"Dimensions.*" buckets are skipped - the
Dimensions.* ones duplicate geom_volume/geom_surface_area, the rest are
authoring-tool-typing leakage under a different name); free-text/
high-cardinality values are skipped (same reasoning as "Reference" catalog
codes already being excluded); only keys at or above
training.data.PSET_MIN_OCCURRENCES are reported.

Read-only: does not modify labels.jsonl or tabular.parquet. Prints
candidates for manual review - adding any of them to PSET_BOOL_KEYS/
PSET_NUMERIC_KEYS in training/data.py is a deliberate editorial decision,
same as how the existing curated lists were built.

Run standalone:
    venv\\Scripts\\python.exe scripts\\scan_pset_frequency.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import storage  # noqa: E402
from training.data import PSET_BOOL_KEYS, PSET_MIN_OCCURRENCES, PSET_NUMERIC_KEYS  # noqa: E402

ALREADY_CURATED = set(PSET_BOOL_KEYS) | set(PSET_NUMERIC_KEYS)


def classify_value(v) -> str | None:
    """Mirrors the existing curation's implicit rules: bool-like, numeric-
    like, or free-text (skipped). Returns None for values too ambiguous/
    inconsistent to classify confidently."""
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "numeric"
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "false", "yes", "no", "y", "n"):
            return "bool"
        try:
            float(v)
            return "numeric"
        except ValueError:
            return "text"
    return None


def main():
    rows = storage.list_labels()
    print(f"Scanning {len(rows)} label records...")

    occurrence: Counter[str] = Counter()
    type_votes: dict[str, Counter[str]] = {}

    for r in rows:
        psets_json = r.get("psets_json")
        if not psets_json:
            continue
        try:
            psets = json.loads(psets_json)
        except (TypeError, ValueError):
            continue
        for pset_name, props in psets.items():
            if not pset_name.startswith("Pset_"):
                continue
            if not isinstance(props, dict):
                continue
            for prop_name, value in props.items():
                if value is None:
                    continue
                key = f"{pset_name}.{prop_name}"
                kind = classify_value(value)
                if kind is None:
                    continue
                occurrence[key] += 1
                type_votes.setdefault(key, Counter())[kind] += 1

    candidates_bool = []
    candidates_numeric = []
    for key, count in occurrence.most_common():
        if count < PSET_MIN_OCCURRENCES:
            break
        if key in ALREADY_CURATED:
            continue
        votes = type_votes[key]
        dominant_kind, dominant_count = votes.most_common(1)[0]
        if dominant_kind == "text":
            continue  # free-text, same reasoning as excluded "Reference" codes
        # Require the dominant type to cover the large majority of
        # occurrences - a property that's sometimes a number and sometimes
        # free text across different authoring tools isn't reliable signal.
        if dominant_count / count < 0.9:
            continue
        (candidates_bool if dominant_kind == "bool" else candidates_numeric).append((key, count))

    print(f"\nNew bool candidates (>= {PSET_MIN_OCCURRENCES} occurrences, not already curated):")
    for key, count in candidates_bool:
        print(f"  {key}  ({count} occurrences)")
    print(f"\nNew numeric candidates (>= {PSET_MIN_OCCURRENCES} occurrences, not already curated):")
    for key, count in candidates_numeric:
        print(f"  {key}  ({count} occurrences)")

    if not candidates_bool and not candidates_numeric:
        print("  (none - existing curated lists already cover everything qualifying)")


if __name__ == "__main__":
    main()

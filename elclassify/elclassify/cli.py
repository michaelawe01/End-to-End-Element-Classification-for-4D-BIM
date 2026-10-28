"""CLI: python -m elclassify.cli <ifc_path> [--model NAME] [--class NAME] [--list-models]"""
from __future__ import annotations

import argparse
import sys

from elclassify.predictor import BuvisClassifier
from elclassify.registry import list_models


def main() -> None:
    parser = argparse.ArgumentParser(prog="elclassify", description="Classify every element in an IFC file.")
    parser.add_argument("ifc_path", nargs="?", help="Path to an .ifc file")
    parser.add_argument("--model", default="MeshFaceNet", help="Model name (see --list-models)")
    parser.add_argument("--class", dest="target_class", default=None, help="Only report this class, with match count")
    parser.add_argument("--list-models", action="store_true", help="List the 15 available models and exit")
    args = parser.parse_args()

    if args.list_models:
        print(f"{'name':<26} {'accuracy':>9}  {'family':<28} input_type")
        for spec in list_models():
            print(f"{spec.name:<26} {spec.test_accuracy * 100:>8.2f}%  {spec.family:<28} {spec.input_type}")
        return

    if not args.ifc_path:
        parser.error("ifc_path is required unless --list-models is given")

    clf = BuvisClassifier(args.model)
    print(f"Loaded {clf.spec.display_name} ({clf.spec.test_accuracy * 100:.1f}% test accuracy)")

    if args.target_class:
        summary = clf.predict_class_summary(args.ifc_path, args.target_class)
        print(f"\n{summary.matched_count} / {summary.total_count} elements predicted as '{summary.target_class}'")
        if summary.unclassified_count:
            print(f"({summary.unclassified_count} elements could not be classified - no usable geometry for this model)")
        for gid in summary.matched_global_ids[:20]:
            print(f"  {gid}")
        if summary.matched_count > 20:
            print(f"  ... and {summary.matched_count - 20} more")
        return

    predictions = clf.predict_ifc(args.ifc_path)
    counts: dict[str, int] = {}
    for p in predictions:
        key = p.predicted_class or "(unclassified)"
        counts[key] = counts.get(key, 0) + 1

    print(f"\n{len(predictions)} elements classified:")
    for cls, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {cls:<20} {n}")


if __name__ == "__main__":
    sys.exit(main())

"""Merges every evaluation artifact produced by this session's scripts
(full_evaluation.py, measure_architecture_report.py, measure_data_evaluation.py,
measure_robustness.py, build_model_documentation.py, plus the standalone
shap_lightgbm.json / flops_estimate.json / training_cost.json files) into
one JSON blob the report embeds. Run this last, after everything else has
finished."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATASET_DIR

REPORTS_DIR = DATASET_DIR / "training" / "reports"
OUT_PATH = REPORTS_DIR / "report_data.json"


def load(name, required=True):
    path = REPORTS_DIR / name
    if not path.exists():
        if required:
            raise FileNotFoundError(f"missing required artifact: {path}")
        print(f"(optional artifact not found, skipping: {name})")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    data = load("full_evaluation.json")
    data["data_evaluation"] = load("data_evaluation.json")
    data["architecture"] = load("architecture_report.json")
    data["model_documentation"] = load("model_documentation.json")
    data["robustness"] = load("robustness_report.json")
    data["shap_lightgbm"] = load("shap_lightgbm.json", required=False)
    data["flops_estimate"] = load("flops_estimate.json", required=False)
    data["training_cost"] = load("training_cost.json", required=False)
    data["gpu_comparison"] = load("gpu_comparison.json", required=False)
    data["hp_instance_comparison"] = load("hp_instance_comparison.json", required=False)

    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

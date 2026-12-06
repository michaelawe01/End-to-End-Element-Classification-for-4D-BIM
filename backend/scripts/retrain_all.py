"""Runs the full training pipeline end-to-end, from the live labeled
dataset through every model architecture, so a retrain always reflects
whatever classes/labeled data points currently exist (see
scripts/prepare_training_set.py and training/data.py CLASS_NAMES - this
script is what ties them together into one trigger instead of 8 manual
steps).

Stages run as subprocesses (in this same venv, via sys.executable) in
order:
  1. prepare_training_set.py   - curates the balanced training set + writes
                                  class_names.json (fatal if it fails -
                                  nothing downstream can proceed)
  2. build_geometry_tensors.py - builds point/mesh tensors from it (fatal)
  3. build_voxel_tensors.py, build_mv_tensors.py - builds VoxelCNN/MVCNN's
     own tensor caches from the SAME train/test key split as step 2
     (fatal - a stale cache from a previous run's different class list or
     sampling would silently mismatch full_evaluation.py's canonical test
     keys, or train a model against the wrong labels entirely).
  4-7. train_classical.py, train_tabular.py, train_geometry_torch.py,
       train_metric_torch.py - independent of each other; one failing
       (e.g. a transient CUDA OOM) doesn't block the rest, so partial
       progress is never lost.

Deliberately NOT run here: train_geometry.py / train_metric.py, the
Keras/TensorFlow twins of train_geometry_torch.py / train_metric_torch.py
(same architectures, see training/models.py vs training/models_torch.py).
TensorFlow has no GPU path on native Windows at all as of TF>=2.11 (a hard
platform limitation, not a config issue - confirmed via
tf.config.list_physical_devices("GPU") returning empty even with a CUDA
GPU present), so they'd only ever run on CPU - ~340s/epoch, the dominant
cost of a retrain. elclassify's predictor.py already loads exclusively
from the torch_gpu/ artifacts those Keras scripts' outputs were never
even used for serving. They're kept in the repo (not deleted) in case a
non-GPU environment ever needs them again, just excluded from this
pipeline.

After stage 1 succeeds, snapshots training/class_names.json to
training/reports/class_names.json - this is the provenance record
elclassify/elclassify/predictor.py checks before trusting any model
artifact (see its _check_class_list_matches_training), so it's written
even if a later stage fails, as long as the class list itself was
determined.

Writes a full log per stage and a run_summary.json to
data/dataset/training/retrain_runs/<timestamp>/ - this directory is what
GET /api/dataset/retrain/status reads to report progress/results.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import DATASET_DIR  # noqa: E402

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
RUNS_DIR = TRAINING_DIR / "retrain_runs"

PREREQ_STAGES = [
    "prepare_training_set.py", "build_geometry_tensors.py",
    "build_voxel_tensors.py", "build_mv_tensors.py",
]
TRAIN_STAGES = [
    "train_classical.py", "train_tabular.py",
    "train_geometry_torch.py", "train_metric_torch.py",
]


def _script_path(name: str) -> Path:
    if name in PREREQ_STAGES:
        return BACKEND_ROOT / "scripts" / name
    return BACKEND_ROOT / "training" / name


def run_stage(name: str, run_dir: Path, extra_args: list[str] | None = None) -> dict:
    log_path = run_dir / f"{name}.log"
    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            [sys.executable, str(_script_path(name)), *(extra_args or [])],
            cwd=BACKEND_ROOT, stdout=log_file, stderr=subprocess.STDOUT,
        )
    elapsed = time.perf_counter() - t0
    status = "ok" if proc.returncode == 0 else "failed"
    print(f"[{status}] {name} ({elapsed:.1f}s, exit {proc.returncode}) -> {log_path}")
    return {"stage": name, "status": status, "exit_code": proc.returncode,
            "elapsed_s": round(elapsed, 1), "log": str(log_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None,
                         help="Run directory name under retrain_runs/ (default: current UTC timestamp). "
                              "Callers that need to know the run dir before this process finishes "
                              "(e.g. the backend API) should pass this explicitly.")
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now(timezone.utc).isoformat()
    results = []

    prep_result = run_stage("prepare_training_set.py", run_dir)
    results.append(prep_result)
    if prep_result["status"] != "ok":
        _write_summary(run_dir, started_at, results, overall="failed")
        sys.exit(1)

    # Snapshot the class list this run curated against, next to the model
    # artifacts it's about to (re)write - predictor.py checks this before
    # trusting any artifact in REPORTS_DIR. Written even if training stages
    # below fail, so whatever partial set of artifacts DOES get produced is
    # still correctly attributed.
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TRAINING_DIR / "class_names.json", REPORTS_DIR / "class_names.json")

    tensors_result = run_stage("build_geometry_tensors.py", run_dir)
    results.append(tensors_result)
    if tensors_result["status"] != "ok":
        _write_summary(run_dir, started_at, results, overall="failed")
        sys.exit(1)

    for stage in ["build_voxel_tensors.py", "build_mv_tensors.py"]:
        aux_result = run_stage(stage, run_dir)
        results.append(aux_result)
        if aux_result["status"] != "ok":
            _write_summary(run_dir, started_at, results, overall="failed")
            sys.exit(1)

    any_train_failed = False
    for stage in TRAIN_STAGES:
        result = run_stage(stage, run_dir)
        results.append(result)
        if result["status"] != "ok":
            any_train_failed = True

    overall = "completed_with_errors" if any_train_failed else "completed"
    _write_summary(run_dir, started_at, results, overall=overall)
    sys.exit(0 if overall == "completed" else 2)


def _write_summary(run_dir: Path, started_at: str, results: list[dict], overall: str):
    finished_at = datetime.now(timezone.utc).isoformat()
    class_names_path = TRAINING_DIR / "class_names.json"
    class_names = json.loads(class_names_path.read_text()) if class_names_path.exists() else None
    summary = {
        "status": overall, "started_at": started_at, "finished_at": finished_at,
        "class_names": class_names, "stages": results,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== {overall} === -> {run_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()

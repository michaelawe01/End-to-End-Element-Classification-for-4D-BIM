"""Tracks the (at most one) in-flight `scripts/retrain_all.py` subprocess
and reports its status - the backing for POST/GET /api/dataset/retrain.

State is kept in-process (a module-level dict), not the database - a
retrain run is tied to this backend process's lifetime by nature (its
subprocess is a child of this process). If the backend restarts mid-run,
get_status() falls back to scanning retrain_runs/ on disk for the most
recent run_summary.json so a restart doesn't just show "idle" and hide
that a run happened."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import BACKEND_ROOT, DATASET_DIR

RUNS_DIR = DATASET_DIR / "training" / "retrain_runs"
RETRAIN_SCRIPT = BACKEND_ROOT / "scripts" / "retrain_all.py"

_current: Optional[dict] = None  # {"process", "run_id", "run_dir", "started_at", "_log_file"}


def is_running() -> bool:
    return _current is not None and _current["process"].poll() is None


def start_retrain() -> dict:
    global _current
    if is_running():
        raise RuntimeError("A retrain is already in progress")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / "orchestrator.log", "w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(RETRAIN_SCRIPT), "--run-id", run_id],
        cwd=BACKEND_ROOT, stdout=log_file, stderr=subprocess.STDOUT,
    )
    _current = {
        "process": process, "run_id": run_id, "run_dir": run_dir,
        "started_at": datetime.now(timezone.utc).isoformat(), "_log_file": log_file,
    }
    return {"run_id": run_id, "run_dir": str(run_dir)}


def _read_summary(run_dir: Path) -> Optional[dict]:
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        return None
    return json.loads(summary_path.read_text())


def _most_recent_run_dir() -> Optional[Path]:
    if not RUNS_DIR.exists():
        return None
    run_dirs = sorted((d for d in RUNS_DIR.iterdir() if d.is_dir()), key=lambda d: d.name)
    return run_dirs[-1] if run_dirs else None


def get_status() -> dict:
    global _current
    if _current is not None:
        process = _current["process"]
        if process.poll() is None:
            return {
                "status": "running", "run_id": _current["run_id"],
                "run_dir": str(_current["run_dir"]), "started_at": _current["started_at"],
            }
        # Just finished (or finished since the last status check) - close
        # the log handle now that the subprocess is done writing to it.
        if not _current["_log_file"].closed:
            _current["_log_file"].close()
        summary = _read_summary(_current["run_dir"])
        if summary is None:
            return {
                "status": "failed", "run_id": _current["run_id"],
                "run_dir": str(_current["run_dir"]), "started_at": _current["started_at"],
                "error": "Process exited without writing run_summary.json - check orchestrator.log",
            }
        return {**summary, "run_id": _current["run_id"], "run_dir": str(_current["run_dir"])}

    # No run tracked this process lifetime (e.g. just after a backend
    # restart) - fall back to whatever's on disk so a restart doesn't make
    # a real, possibly-still-relevant run invisible.
    run_dir = _most_recent_run_dir()
    if run_dir is None:
        return {"status": "idle"}
    summary = _read_summary(run_dir)
    if summary is None:
        return {"status": "idle", "note": f"Found incomplete run dir {run_dir} with no summary (likely interrupted)"}
    return {**summary, "run_id": run_dir.name, "run_dir": str(run_dir)}

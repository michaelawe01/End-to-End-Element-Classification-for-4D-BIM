"""Elclassify's own tiny HTTP API - a separate process from buvisdata's
backend (port 8001) and frontend (port 5175), so both can run at the same
time with zero conflict. Also doubles as the pluggability surface for BIM
software that isn't Python/TensorFlow-based: any tool that can POST a file
over HTTP can use Elclassify without touching this codebase directly.

Run with:  python -m uvicorn elclassify.server:app --port 8010
"""
from __future__ import annotations

import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from elclassify.predictor import BuvisClassifier
from elclassify.registry import list_models
from training.data import CLASS_NAMES

app = FastAPI(title="Elclassify", description="Standalone IFC element classifier - independent of buvisdata's app")

# Permissive CORS: this API is meant to be called from arbitrary third-party
# BIM tooling/UIs, not just buvisdata's own frontend.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_classifier_cache: dict[str, BuvisClassifier] = {}


def _get_classifier(model_name: str) -> BuvisClassifier:
    if model_name not in _classifier_cache:
        _classifier_cache[model_name] = BuvisClassifier(model_name)
    return _classifier_cache[model_name]


class PredictionOut(BaseModel):
    global_id: str
    ifc_class: str
    name: str | None
    predicted_class: str | None
    confidence: float | None
    had_geometry: bool


class PredictResponse(BaseModel):
    model: str
    total_count: int
    unclassified_count: int
    counts_by_class: dict[str, int]
    predictions: list[PredictionOut]
    elapsed_seconds: float


class ClassSummaryResponse(BaseModel):
    model: str
    target_class: str
    matched_count: int
    total_count: int
    unclassified_count: int
    matched_global_ids: list[str]
    elapsed_seconds: float


@app.get("/api/models")
def get_models():
    return [
        {
            "name": spec.name, "display_name": spec.display_name, "family": spec.family,
            "test_accuracy": spec.test_accuracy, "input_type": spec.input_type,
        }
        for spec in list_models()
    ]


@app.get("/api/classes")
def get_classes():
    return list(CLASS_NAMES)


def _save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "model.ifc").suffix or ".ifc"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(file.file.read())
    finally:
        tmp.close()
    return Path(tmp.name)


def _build_predict_response(model: str, preds, elapsed_seconds: float) -> PredictResponse:
    counts: dict[str, int] = {}
    for p in preds:
        key = p.predicted_class or "(unclassified)"
        counts[key] = counts.get(key, 0) + 1

    return PredictResponse(
        model=model,
        total_count=len(preds),
        unclassified_count=sum(1 for p in preds if p.predicted_class is None),
        counts_by_class=counts,
        elapsed_seconds=elapsed_seconds,
        predictions=[
            PredictionOut(
                global_id=p.global_id, ifc_class=p.ifc_class, name=p.name,
                predicted_class=p.predicted_class, confidence=p.confidence, had_geometry=p.had_geometry,
            )
            for p in preds
        ],
    )


# ----------------------------------------------------------- async jobs ---
# A real progress bar needs the server to report *incremental* progress
# during a potentially long classify call (large IFC files can take a
# while) - a single blocking request/response can't do that, so jobs run
# in a background thread and the frontend polls status until done.

class _Job:
    def __init__(self, total_hint: int = 0):
        self.status = "running"  # running | done | error
        self.processed = 0
        self.total = total_hint
        self.started_at = time.perf_counter()
        self.elapsed_seconds: Optional[float] = None
        self.result: Optional[PredictResponse] = None
        self.error: Optional[str] = None


_jobs: dict[str, _Job] = {}
_jobs_lock = threading.Lock()


def _run_predict_job(job_id: str, model: str, tmp_path: Path) -> None:
    job = _jobs[job_id]

    def on_progress(processed: int, total: int) -> None:
        job.processed = processed
        job.total = total

    try:
        clf = _get_classifier(model)
        preds = clf.predict_ifc(str(tmp_path), on_progress=on_progress)
        elapsed = time.perf_counter() - job.started_at
        job.result = _build_predict_response(model, preds, elapsed)
        job.elapsed_seconds = elapsed
        job.status = "done"
    except Exception as exc:  # noqa: BLE001 - surfaced to the client as job.error
        job.error = str(exc)
        job.status = "error"
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/predict/start")
def predict_start(model: str, file: UploadFile = File(...)):
    try:
        _get_classifier(model)  # fail fast on an unknown model name, before spawning the thread
    except (ValueError, RuntimeError) as exc:
        # ValueError: unknown model name. RuntimeError: a known model whose
        # saved artifact was trained on a class list that no longer matches
        # the live one (see predictor.BuvisClassifier._check_class_list_matches_training) -
        # needs a retrain, not a crash.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tmp_path = _save_upload(file)
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = _Job()

    thread = threading.Thread(target=_run_predict_job, args=(job_id, model, tmp_path), daemon=True)
    thread.start()
    return {"job_id": job_id}


@app.get("/api/predict/status/{job_id}")
def predict_status(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")

    progress = int(100 * job.processed / job.total) if job.total else 0
    response = {
        "status": job.status,
        "progress": min(progress, 99) if job.status == "running" else (100 if job.status == "done" else progress),
        "processed": job.processed,
        "total": job.total,
        "elapsed_seconds": job.elapsed_seconds if job.elapsed_seconds is not None else (time.perf_counter() - job.started_at),
    }
    if job.status == "done":
        response["result"] = job.result
    elif job.status == "error":
        response["error"] = job.error
    return response


# ------------------------------------------------- synchronous endpoints ---
# Kept for simple one-shot programmatic use (CLI, scripts, other BIM tools
# that don't want to poll) - the frontend uses the job-based endpoints
# above instead, for the progress bar.

@app.post("/api/predict", response_model=PredictResponse)
def predict(model: str, file: UploadFile = File(...)):
    try:
        clf = _get_classifier(model)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tmp_path = _save_upload(file)
    started = time.perf_counter()
    try:
        preds = clf.predict_ifc(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    return _build_predict_response(model, preds, time.perf_counter() - started)


@app.post("/api/predict-class", response_model=ClassSummaryResponse)
def predict_class(model: str, target_class: str, file: UploadFile = File(...)):
    try:
        clf = _get_classifier(model)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tmp_path = _save_upload(file)
    started = time.perf_counter()
    try:
        summary = clf.predict_class_summary(str(tmp_path), target_class)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    return ClassSummaryResponse(
        model=summary.model, target_class=summary.target_class,
        matched_count=summary.matched_count, total_count=summary.total_count,
        unclassified_count=summary.unclassified_count, matched_global_ids=summary.matched_global_ids,
        elapsed_seconds=time.perf_counter() - started,
    )

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import FileResponse

from app import db, feature_cache, ingest, storage, session as session_mod

router = APIRouter(prefix="/api/models", tags=["models"])

MAX_BATCH_UPLOAD = 10


def _decorate(model: dict) -> dict:
    model["unique_classes"] = json.loads(model["unique_classes_json"])
    elements = db.list_elements(model["id"])
    labeled = sum(1 for e in elements if e["label"])
    model["labeled_count"] = labeled
    model["unlabeled_count"] = len(elements) - labeled

    # "Warm" now means "the one-time extraction pass finished and every
    # element is in the persistent feature cache", not "a live session is
    # resident" - sessions get dropped the moment warming finishes (see
    # app/session.py), so this has to be a durable signal that survives that
    # drop. Not every IfcElement has a geometry representation (openings,
    # some containers), so cached-row-count never equals element_count for
    # most models - db.is_model_cache_complete is an explicit flag set once
    # the pass genuinely finishes, rather than a count comparison that could
    # never be satisfied. While a pass is actively running, the live session
    # (if any) gives a finer-grained progress count for the progress bar.
    cached_count = db.count_feature_cache(model["id"])
    live_session = session_mod.get_session(model["id"])
    model["geometry_warm"] = db.is_model_cache_complete(model["id"])
    model["geometry_warm_progress"] = live_session.warm_progress if live_session else cached_count
    model["geometry_warm_total"] = live_session.warm_total if live_session else model["element_count"]
    # Distinct from geometry_warm: true only while a warm pass is actively
    # running right now (a session exists and hasn't finished yet). Warming
    # is lazy/on-demand per model now, not eager at upload time - most
    # uploaded models will never be "warm" until someone views them, so the
    # frontend must not poll on "not warm yet" (effectively forever for a
    # large library) - only on "something is actively in progress".
    model["geometry_warming"] = bool(live_session) and not live_session.warm
    return model


def _is_ifc_filename(name: str) -> bool:
    return name.lower().endswith((".ifc", ".ifcxml", ".ifczip"))


@router.post("/upload")
async def upload_model(file: UploadFile = File(...)):
    if not _is_ifc_filename(file.filename):
        raise HTTPException(400, "Expected a .ifc/.ifcxml/.ifczip file")
    raw = await file.read()
    try:
        model = ingest.save_and_parse_model(file.filename, raw)
    except Exception as e:
        raise HTTPException(400, f"Failed to parse IFC file: {e}")
    return _decorate(model)


@router.post("/upload-batch")
async def upload_models_batch(files: list[UploadFile] = File(...)):
    if len(files) > MAX_BATCH_UPLOAD:
        raise HTTPException(400, f"Max {MAX_BATCH_UPLOAD} files per batch")

    results = []
    for file in files:
        if not _is_ifc_filename(file.filename):
            results.append({"filename": file.filename, "error": "Expected a .ifc/.ifcxml/.ifczip file"})
            continue
        try:
            raw = await file.read()
            model = ingest.save_and_parse_model(file.filename, raw)
            results.append(_decorate(model))
        except Exception as e:
            results.append({"filename": file.filename, "error": f"Failed to parse: {e}"})
    return results


@router.get("")
def list_models():
    return [_decorate(m) for m in db.list_models()]


@router.get("/{model_id}/summary")
def model_summary(model_id: int):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    return _decorate(model)


@router.get("/{model_id}/file")
def model_file(model_id: int):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    if not Path(model["path"]).exists():
        raise HTTPException(404, "Model file is missing from disk - it may have been deleted outside the app")
    return FileResponse(model["path"], media_type="application/octet-stream", filename=model["original_name"])


@router.get("/{model_id}/elements")
def model_elements(
    model_id: int,
    unlabeled_only: bool = Query(False),
    ifc_class: str | None = Query(None),
):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    return db.list_elements(model_id, unlabeled_only=unlabeled_only, ifc_class=ifc_class)


@router.get("/{model_id}/classes")
def model_classes(model_id: int):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    return db.element_class_breakdown(model_id)


@router.delete("/{model_id}")
def delete_model(model_id: int, force: bool = Query(False)):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")

    existing_labels = [
        r for r in storage.list_labels()
        if r.get("model_id") == model_id or r.get("source_filename") == model["filename"]
    ]
    if existing_labels and not force:
        raise HTTPException(
            409,
            f"'{model['original_name']}' has {len(existing_labels)} classified element(s). "
            f"Pass force=true to delete it anyway (this also removes those classifications "
            f"and frees their class-budget slots).",
        )

    for record in existing_labels:
        deleted = storage.delete_label(record["key"])
        if deleted:
            label = deleted.get("label")
            global_id = deleted.get("global_id")
            if label and global_id:
                db.unrecord_classification(model_id, global_id, label)

    # Drop the in-memory session (and its open ifcopenshell file handle)
    # before touching anything on disk - on Windows, an open handle left
    # over from an earlier request can make the unlink() below fail with a
    # file-in-use error.
    session_mod.drop_session(model_id)
    db.delete_model_rows(model_id)

    # DB rows (the source of truth for everything the UI shows) are already
    # gone at this point - a failure removing the physical .ifc file or its
    # cache directory is a disk-cleanup nicety, not something that should
    # make the whole delete request fail/500 after the real work succeeded
    # (seen in practice: a lingering file lock from a previous process threw
    # here and left the model "half deleted" - rows gone, record still
    # appearing to exist because the request never returned 200).
    try:
        Path(model["path"]).unlink(missing_ok=True)
    except OSError:
        pass
    try:
        feature_cache.drop_model_cache(model["filename"])
    except OSError:
        pass

    return {"ok": True, "deleted_labels": len(existing_labels), "budgets": db.get_class_budgets()}

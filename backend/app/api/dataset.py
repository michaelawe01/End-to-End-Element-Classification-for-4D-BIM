from fastapi import APIRouter, HTTPException, Query

from app import db, ingest, storage
from app.config import TARGET_CLASSES, MIN_MODELS_PER_CLASS
from app.extraction import extract_all
from app.schemas import ClassifyIn, DatasetConfigIn, SettingsIn

router = APIRouter(prefix="/api/dataset", tags=["dataset"])


@router.get("/classes")
def classes():
    return {"classes": TARGET_CLASSES, "min_models_per_class": MIN_MODELS_PER_CLASS}


@router.post("/config")
def configure(body: DatasetConfigIn):
    if body.target_per_class <= 0:
        raise HTTPException(400, "target_per_class must be positive")
    db.set_all_class_targets(body.target_per_class)
    return db.get_class_budgets()


@router.get("/status")
def status():
    return {
        "budgets": db.get_class_budgets(),
        "min_models_per_class": MIN_MODELS_PER_CLASS,
        "enforce_model_diversity": db.get_enforce_diversity(),
    }


@router.post("/reconcile")
def reconcile():
    """Recomputes class_budget/class_model_contrib from the ground-truth
    deduplicated label records, correcting any drift."""
    counts = db.reconcile_class_counts(storage.list_labels())
    return {"counts": counts, "budgets": db.get_class_budgets()}


@router.get("/settings")
def get_settings():
    return {
        "enforce_model_diversity": db.get_enforce_diversity(),
        "min_models_per_class": MIN_MODELS_PER_CLASS,
    }


@router.post("/settings")
def update_settings(body: SettingsIn):
    db.set_enforce_diversity(body.enforce_model_diversity)
    return {
        "enforce_model_diversity": db.get_enforce_diversity(),
        "budgets": db.get_class_budgets(),
    }


@router.post("/classify")
def classify(body: ClassifyIn):
    if body.label not in TARGET_CLASSES:
        raise HTTPException(400, f"Unknown class '{body.label}'")

    model = db.get_model(body.model_id)
    if not model:
        raise HTTPException(404, "Model not found")

    row = db.get_element_row(body.model_id, body.global_id)
    if not row:
        raise HTTPException(404, "Element not found in this model")

    ok, reason = db.can_classify(body.label, body.model_id)
    if not ok:
        raise HTTPException(409, reason)

    model_session = ingest.ensure_session_loaded(model)
    element = model_session.get_element(body.global_id)
    if element is None:
        raise HTTPException(404, "Element not found in parsed IFC file")

    result = extract_all(model_session.ifc_file, element, context=model_session.context, shape=model_session.get_shape(element))
    tabular = result["tabular"]
    tabular["label"] = body.label

    npz_path = storage.write_geometry_npz(model["filename"], body.global_id, result["geometry_arrays"])
    storage.append_label_record(
        body.model_id, model["filename"], body.global_id, body.label, tabular, npz_path
    )

    # If this element already had a different label, back out its old counts first.
    previous_label = row.get("label")
    if previous_label and previous_label != body.label:
        db.unrecord_classification(body.model_id, body.global_id, previous_label)
    if previous_label != body.label:
        db.record_classification(body.model_id, body.global_id, body.label)

    return {"ok": True, "budgets": db.get_class_budgets()}


@router.post("/export")
def export():
    return storage.export_dataset_parquet()


@router.get("/labels")
def list_labels(
    model_id: int | None = Query(None),
    label: str | None = Query(None),
    ifc_class: str | None = Query(None),
):
    rows = storage.list_labels()
    names_by_filename = {m["filename"]: m["original_name"] for m in db.list_models()}
    for r in rows:
        r["model_original_name"] = names_by_filename.get(r.get("source_filename"))
    if model_id is not None:
        rows = [r for r in rows if r.get("model_id") == model_id]
    if label:
        rows = [r for r in rows if r.get("label") == label]
    if ifc_class:
        rows = [r for r in rows if r.get("ifc_class") == ifc_class]
    return rows


@router.get("/labels/{key}/mesh")
def label_mesh(key: str):
    record = storage.get_label(key)
    if not record:
        raise HTTPException(404, "Labeled element not found")
    npz_rel = record.get("geometry_npz_path")
    if not npz_rel:
        return {}
    try:
        return storage.load_mesh_arrays(npz_rel)
    except FileNotFoundError:
        raise HTTPException(404, "Geometry file missing for this element")


@router.delete("/labels/{key}")
def delete_label(key: str):
    record = storage.delete_label(key)
    if not record:
        raise HTTPException(404, "Labeled element not found")

    model_id = record.get("model_id")
    if model_id is None:
        # Back-compat for records written before model_id was stored.
        model = db.get_model_by_filename(record.get("source_filename", ""))
        model_id = model["id"] if model else None
    global_id = record.get("global_id")
    label = record.get("label")
    if model_id is not None and global_id and label:
        db.unrecord_classification(model_id, global_id, label)
        db.clear_label(model_id, global_id)

    return {"ok": True, "budgets": db.get_class_budgets()}

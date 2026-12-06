from fastapi import APIRouter, HTTPException, Query

from app import db, feature_cache, ingest, merge, storage, training_runner
from app.config import MIN_MODELS_PER_CLASS
from app.extraction import extract_all
from app.schemas import ClassCreateIn, ClassifyIn, DatasetConfigIn, MergeClassifyIn, SettingsIn

router = APIRouter(prefix="/api/dataset", tags=["dataset"])


@router.get("/classes")
def classes():
    return {"classes": db.list_class_names(), "min_models_per_class": MIN_MODELS_PER_CLASS}


@router.post("/classes")
def create_class(body: ClassCreateIn):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "Class name cannot be blank")
    if name in db.list_class_names():
        raise HTTPException(400, f"Class '{name}' already exists")
    db.add_class(name)
    return {"classes": db.list_class_names(), "budgets": db.get_class_budgets()}


@router.delete("/classes/{name}")
def remove_class(name: str, force: bool = Query(False)):
    if name not in db.list_class_names():
        raise HTTPException(404, f"Unknown class '{name}'")
    existing_labels = [r for r in storage.list_labels() if r.get("label") == name]
    if existing_labels and not force:
        raise HTTPException(
            409,
            f"'{name}' is still assigned to {len(existing_labels)} labeled element(s). "
            f"Pass force=true to delete it anyway (this also removes those classifications, "
            f"clearing those elements back to unlabeled so they can be reclassified).",
        )

    for record in existing_labels:
        deleted = storage.delete_label(record["key"])
        if deleted:
            model_id = deleted.get("model_id")
            global_id = deleted.get("global_id")
            if model_id is not None and global_id:
                db.clear_label(model_id, global_id)

    db.delete_class(name)
    return {"classes": db.list_class_names(), "budgets": db.get_class_budgets()}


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
    if body.label not in db.list_class_names():
        raise HTTPException(400, f"Unknown class '{body.label}'")

    model = db.get_model(body.model_id)
    if not model:
        raise HTTPException(404, "Model not found")

    row = db.get_element_row(body.model_id, body.global_id)
    if not row:
        raise HTTPException(404, "Element not found in this model")
    if row.get("merged_into_key"):
        raise HTTPException(
            409,
            "This element was consumed by a merge and can't be classified on its own - "
            "its geometry is already part of a merged record.",
        )

    ok, reason = db.can_classify(body.label, body.model_id)
    if not ok:
        raise HTTPException(409, reason)

    # Cache hit: classify this element without opening the source IFC file at
    # all - the common case once the model's background warm pass has run.
    cached = feature_cache.get(body.model_id, body.global_id)
    if cached is not None:
        result = cached
    else:
        try:
            model_session = ingest.ensure_session_loaded(model)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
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


@router.post("/classify-merged")
def classify_merged(body: MergeClassifyIn):
    """Combines several elements' geometry into one synthetic entity and
    classifies it as a single record - for fragments that together
    represent one physical component (see app/merge.py). The constituent
    elements are marked consumed (merged_into_key) so they can't also be
    classified individually, which would double-count the same geometry."""
    if body.label not in db.list_class_names():
        raise HTTPException(400, f"Unknown class '{body.label}'")
    if len(body.global_ids) < 2:
        raise HTTPException(400, "Merging requires at least 2 elements")

    model = db.get_model(body.model_id)
    if not model:
        raise HTTPException(404, "Model not found")

    rows = []
    for gid in body.global_ids:
        row = db.get_element_row(body.model_id, gid)
        if not row:
            raise HTTPException(404, f"Element not found in this model: {gid}")
        if row.get("merged_into_key"):
            raise HTTPException(409, f"Element {gid} was already consumed by a previous merge")
        rows.append(row)

    ok, reason = db.can_classify(body.label, body.model_id)
    if not ok:
        raise HTTPException(409, reason)

    try:
        model_session = ingest.ensure_session_loaded(model)
    except FileNotFoundError as e:
        model_session = None  # cache-only path still works if every element is already cached
        session_error = e
    else:
        session_error = None

    parts = []
    for gid in body.global_ids:
        cached = feature_cache.get(body.model_id, gid)
        if cached is not None:
            parts.append(cached)
            continue
        if model_session is None:
            raise HTTPException(404, str(session_error))
        element = model_session.get_element(gid)
        if element is None:
            raise HTTPException(404, f"Element not found in parsed IFC file: {gid}")
        parts.append(
            extract_all(model_session.ifc_file, element, context=model_session.context, shape=model_session.get_shape(element))
        )

    merged = merge.merge_elements(parts, body.global_ids)
    merged_key_id = merge.merged_global_id(body.global_ids)
    tabular = merged["tabular"]
    tabular["label"] = body.label

    npz_path = storage.write_geometry_npz(model["filename"], merged_key_id, merged["geometry_arrays"])
    storage.append_label_record(
        body.model_id, model["filename"], merged_key_id, body.label, tabular, npz_path
    )
    db.mark_elements_merged(body.model_id, body.global_ids, merged_key_id)
    db.record_classification(body.model_id, merged_key_id, body.label)

    return {"ok": True, "merged_key": merged_key_id, "budgets": db.get_class_budgets()}


@router.post("/export")
def export():
    return storage.export_dataset_parquet()


@router.post("/retrain")
def retrain():
    """Kicks off scripts/retrain_all.py in the background (a full retrain
    takes minutes, not something to run synchronously in a request) against
    whatever classes/labeled data currently exist. Returns immediately -
    poll /retrain/status for progress."""
    try:
        return training_runner.start_retrain()
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@router.get("/retrain/status")
def retrain_status():
    return training_runner.get_status()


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

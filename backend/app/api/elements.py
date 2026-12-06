from fastapi import APIRouter, HTTPException

from app import db, feature_cache, ingest, storage
from app.extraction import extract_all

router = APIRouter(prefix="/api/models/{model_id}/elements", tags=["elements"])

# Metadata fields append_label_record mixes in alongside the flat tabular
# feature dict when it writes a label record - excluded when reconstructing
# "features" from a label record so the shape matches what extract_all()
# returns (and what FeaturePanel expects), not the on-disk record layout.
_LABEL_RECORD_METADATA_KEYS = {
    "key", "model_id", "source_filename", "global_id", "label",
    "classified_at", "geometry_npz_path",
}


def _arrays_to_lists(arrays: dict) -> dict:
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in arrays.items()}


@router.get("/{global_id}")
def element_detail(model_id: int, global_id: str):
    model = db.get_model(model_id)
    if not model:
        raise HTTPException(404, "Model not found")

    row = db.get_element_row(model_id, global_id)
    if not row:
        raise HTTPException(404, "Element not found in this model")

    # Already classified: show exactly what's stored in the labeled dataset
    # (the NPZ/tabular data that actually gets exported to parquet), not a
    # separately cached or freshly re-extracted version that could drift
    # from it - this is how the two silently ended up different before.
    if row.get("label"):
        label_record = storage.get_label(storage.element_key(model["filename"], global_id))
        if label_record:
            try:
                mesh_arrays = storage.load_mesh_arrays(label_record["geometry_npz_path"])
            except FileNotFoundError:
                mesh_arrays = {}
            features = {k: v for k, v in label_record.items() if k not in _LABEL_RECORD_METADATA_KEYS}
            return {
                "model_id": model_id,
                "global_id": global_id,
                "label": row.get("label"),
                "merged_into": row.get("merged_into_key"),
                "features": features,
                "mesh": mesh_arrays,
            }

    # Cache hit: served straight from disk, no need to open the source IFC
    # file at all - this is the common case once a model has been viewed
    # once (its background warm pass populates the cache for every element).
    cached = feature_cache.get(model_id, global_id)
    if cached is not None:
        return {
            "model_id": model_id,
            "global_id": global_id,
            "label": row.get("label"),
            "merged_into": row.get("merged_into_key"),
            "features": cached["tabular"],
            "mesh": _arrays_to_lists(cached["geometry_arrays"]),
        }

    try:
        model_session = ingest.ensure_session_loaded(model)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    element = model_session.get_element(global_id)
    if element is None:
        raise HTTPException(404, "Element not found in parsed IFC file")

    result = extract_all(model_session.ifc_file, element, context=model_session.context, shape=model_session.get_shape(element))

    return {
        "model_id": model_id,
        "global_id": global_id,
        "label": row.get("label"),
        "merged_into": row.get("merged_into_key"),
        "features": result["tabular"],
        "mesh": _arrays_to_lists(result["geometry_arrays"]),
    }

from fastapi import APIRouter, HTTPException

from app import db, ingest
from app.extraction import extract_all

router = APIRouter(prefix="/api/models/{model_id}/elements", tags=["elements"])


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

    model_session = ingest.ensure_session_loaded(model)
    element = model_session.get_element(global_id)
    if element is None:
        raise HTTPException(404, "Element not found in parsed IFC file")

    result = extract_all(model_session.ifc_file, element, context=model_session.context, shape=model_session.get_shape(element))

    return {
        "model_id": model_id,
        "global_id": global_id,
        "label": row.get("label"),
        "features": result["tabular"],
        "mesh": _arrays_to_lists(result["geometry_arrays"]),
    }

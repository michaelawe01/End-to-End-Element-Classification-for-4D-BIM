"""Model upload / parse / summarize pipeline."""

from __future__ import annotations

import uuid
from collections import Counter
from pathlib import Path

import ifcopenshell

from app import db, session
from app.config import MODELS_DIR


def save_and_parse_model(original_name: str, raw_bytes: bytes) -> dict:
    stem = Path(original_name).stem
    safe_name = f"{stem}_{uuid.uuid4().hex[:8]}.ifc"
    dest_path = MODELS_DIR / safe_name
    dest_path.write_bytes(raw_bytes)

    try:
        ifc_file = ifcopenshell.open(str(dest_path))
        elements = ifc_file.by_type("IfcElement")
        class_counts = Counter(el.is_a() for el in elements)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise

    model_id = db.insert_model(
        filename=safe_name,
        original_name=original_name,
        path=dest_path,
        schema_version=ifc_file.schema,
        element_count=len(elements),
        unique_classes=dict(class_counts),
    )

    db.upsert_elements_bulk(
        model_id,
        [
            {
                "global_id": el.GlobalId,
                "ifc_class": el.is_a(),
                "predefined_type": str(getattr(el, "PredefinedType", None))
                if getattr(el, "PredefinedType", None) is not None
                else None,
                "name": getattr(el, "Name", None),
                "object_type": getattr(el, "ObjectType", None),
            }
            for el in elements
        ],
    )

    session.register_session(model_id, ifc_file, str(dest_path))

    return db.get_model(model_id)


def ensure_session_loaded(model_row: dict) -> session.ModelSession:
    existing = session.get_session(model_row["id"])
    if existing is not None:
        return existing
    path = Path(model_row["path"])
    if not path.exists():
        # The DB record survives independently of the file on disk - this
        # happens if the .ifc was deleted/moved outside the app (manually,
        # or by an external cleanup) without going through DELETE
        # /api/models/{id}, which would have removed both together.
        raise FileNotFoundError(f"Model file is missing from disk: {path}")
    ifc_file = ifcopenshell.open(str(path))
    return session.register_session(model_row["id"], ifc_file, str(path))

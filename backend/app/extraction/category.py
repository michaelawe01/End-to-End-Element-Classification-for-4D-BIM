"""Category 7: IFC class + PredefinedType + ObjectType/Name."""

from __future__ import annotations

from typing import Any


def extract_category(element) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ifc_class": None,
        "predefined_type": None,
        "object_type": None,
        "name": None,
    }
    try:
        out["ifc_class"] = element.is_a()
    except Exception:
        pass
    try:
        pdt = getattr(element, "PredefinedType", None)
        out["predefined_type"] = str(pdt) if pdt is not None else None
    except Exception:
        pass
    try:
        out["object_type"] = getattr(element, "ObjectType", None)
    except Exception:
        pass
    try:
        out["name"] = getattr(element, "Name", None)
    except Exception:
        pass
    return out

"""Category 2: IfcElementQuantity - length, width, height, gross/net area,
volume, as reported by the model author (not re-derived from geometry)."""

from __future__ import annotations

from typing import Any

import ifcopenshell.util.element as E

_WANTED = {
    "length": ["Length", "NominalLength"],
    "width": ["Width", "NominalWidth"],
    "height": ["Height", "NominalHeight"],
    "depth": ["Depth", "NominalDepth"],
    "gross_area": ["GrossArea", "GrossSideArea"],
    "net_area": ["NetArea", "NetSideArea"],
    "gross_volume": ["GrossVolume"],
    "net_volume": ["NetVolume"],
    "perimeter": ["Perimeter"],
}


def extract_quantities(element) -> dict[str, Any]:
    out: dict[str, Any] = {f"qto_{key}": None for key in _WANTED}

    try:
        psets = E.get_psets(element, qtos_only=True)
    except Exception:
        return out

    flat: dict[str, float] = {}
    for _qto_name, qto_values in (psets or {}).items():
        for prop_name, value in qto_values.items():
            if prop_name == "id":
                continue
            if isinstance(value, (int, float)):
                flat.setdefault(prop_name, value)

    for out_key, candidates in _WANTED.items():
        for candidate in candidates:
            if candidate in flat:
                out[f"qto_{out_key}"] = float(flat[candidate])
                break

    return out

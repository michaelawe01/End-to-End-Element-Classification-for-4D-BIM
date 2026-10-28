"""Category 5: is-filled-in-opening (strong Door/Window signal), voids
present, connection count."""

from __future__ import annotations

from typing import Any


def extract_relationships(element) -> dict[str, Any]:
    out: dict[str, Any] = {
        "fills_opening": False,
        "has_openings": False,
        "opening_count": 0,
        "connection_count": 0,
    }

    try:
        fills = getattr(element, "FillsVoids", ()) or ()
        out["fills_opening"] = len(fills) > 0
    except Exception:
        pass

    try:
        openings = getattr(element, "HasOpenings", ()) or ()
        out["has_openings"] = len(openings) > 0
        out["opening_count"] = len(openings)
    except Exception:
        pass

    try:
        connects_to = getattr(element, "ConnectedTo", ()) or ()
        connects_from = getattr(element, "ConnectedFrom", ()) or ()
        out["connection_count"] = len(connects_to) + len(connects_from)
    except Exception:
        pass

    return out

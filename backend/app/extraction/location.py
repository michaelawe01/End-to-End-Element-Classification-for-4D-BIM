"""Category 6: relative position (elevation above ground, position within
the model's overall bounding envelope) - resolved from the ObjectPlacement
chain. Deliberately does NOT expose raw project X/Y/Z."""

from __future__ import annotations

from typing import Any

import ifcopenshell.util.placement as P


def extract_location(element, shape, context: dict | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "elevation_above_ground": None,
        "envelope_fraction_x": None,
        "envelope_fraction_y": None,
        "envelope_fraction_z": None,
    }

    context = context or {}
    ground_elevation = context.get("ground_elevation")
    bbox_min = context.get("model_bbox_min")
    bbox_max = context.get("model_bbox_max")

    world_point = None
    try:
        matrix = P.get_local_placement(element.ObjectPlacement)
        world_point = matrix[:3, 3]
    except Exception:
        pass

    if world_point is None and shape is not None:
        try:
            import numpy as np

            verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
            if verts.shape[0]:
                world_point = verts.mean(axis=0)
        except Exception:
            pass

    if world_point is None:
        return out

    if ground_elevation is not None:
        out["elevation_above_ground"] = float(world_point[2] - ground_elevation)

    if bbox_min is not None and bbox_max is not None:
        span = [bbox_max[i] - bbox_min[i] for i in range(3)]
        fracs = []
        for i in range(3):
            if span[i] > 1e-9:
                fracs.append(float((world_point[i] - bbox_min[i]) / span[i]))
            else:
                fracs.append(None)
        out["envelope_fraction_x"], out["envelope_fraction_y"], out["envelope_fraction_z"] = fracs

    return out

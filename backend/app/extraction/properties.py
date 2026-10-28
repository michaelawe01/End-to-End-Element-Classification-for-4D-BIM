"""Category 3: Pset values, material name, layer count/total thickness."""

from __future__ import annotations

import json
from typing import Any

import ifcopenshell.util.element as E


def _safe_jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return str(value)
    except Exception:
        return None


def extract_properties(element) -> dict[str, Any]:
    out: dict[str, Any] = {
        "psets_json": None,
        "material_name": None,
        "material_names": None,
        "material_layer_count": None,
        "material_total_thickness": None,
    }

    try:
        psets = E.get_psets(element, psets_only=True)
        clean = {
            pset_name: {k: _safe_jsonable(v) for k, v in values.items() if k != "id"}
            for pset_name, values in (psets or {}).items()
        }
        out["psets_json"] = json.dumps(clean) if clean else None
    except Exception:
        pass

    try:
        material = E.get_material(element)
        if material is not None:
            if material.is_a("IfcMaterial"):
                out["material_name"] = material.Name
                out["material_names"] = material.Name
            elif material.is_a("IfcMaterialLayerSet") or material.is_a("IfcMaterialLayerSetUsage"):
                layer_set = material
                if material.is_a("IfcMaterialLayerSetUsage"):
                    layer_set = material.ForLayerSet
                layers = layer_set.MaterialLayers or ()
                names = [l.Material.Name for l in layers if l.Material]
                thicknesses = [l.LayerThickness for l in layers if l.LayerThickness is not None]
                out["material_names"] = ", ".join(n for n in names if n) or None
                out["material_name"] = names[0] if names else None
                out["material_layer_count"] = len(layers) if layers else None
                out["material_total_thickness"] = float(sum(thicknesses)) if thicknesses else None
            elif material.is_a("IfcMaterialConstituentSet"):
                constituents = material.MaterialConstituents or ()
                names = [c.Material.Name for c in constituents if c.Material]
                out["material_names"] = ", ".join(n for n in names if n) or None
                out["material_name"] = names[0] if names else None
            elif material.is_a("IfcMaterialProfileSet"):
                profiles = material.MaterialProfiles or ()
                names = [p.Material.Name for p in profiles if p.Material]
                out["material_names"] = ", ".join(n for n in names if n) or None
                out["material_name"] = names[0] if names else None
    except Exception:
        pass

    return out

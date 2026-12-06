"""Category 4: containing storey/building/site, index within storey,
relative elevation within storey."""

from __future__ import annotations

from typing import Any

import ifcopenshell
import ifcopenshell.util.element as E
import ifcopenshell.util.placement as P


def _storey_contained_global_ids(storey) -> list[str]:
    ids: list[str] = []
    for rel in getattr(storey, "ContainsElements", ()) or ():
        for el in rel.RelatedElements or ():
            try:
                ids.append(el.GlobalId)
            except Exception:
                pass
    return sorted(ids)


def extract_hierarchy(ifc_file: ifcopenshell.file, element) -> dict[str, Any]:
    out: dict[str, Any] = {
        "storey_name": None,
        "container_type": None,
        "building_name": None,
        "site_name": None,
        "facility_name": None,
        "index_in_storey": None,
        "storey_elevation": None,
        "relative_elevation_in_storey": None,
    }

    try:
        storey = E.get_container(element)
    except Exception:
        storey = None

    if storey is None:
        return out

    try:
        out["storey_name"] = storey.Name
    except Exception:
        pass

    try:
        out["container_type"] = storey.is_a()
    except Exception:
        pass

    try:
        out["storey_elevation"] = float(storey.Elevation) if storey.Elevation is not None else None
    except Exception:
        pass

    # Walk up Decomposes to find building / site / facility. Classic building
    # models decompose Site -> Building -> Storey; IFC4.3 infrastructure
    # models commonly decompose Site -> Facility (IfcBridge/IfcRoad/...) ->
    # FacilityPart instead, with no IfcBuilding at all - building_name
    # correctly stays None for those, while facility_name picks up the
    # equivalent top-level container.
    try:
        current = storey
        seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if current.is_a("IfcBuilding"):
                out["building_name"] = current.Name
            if current.is_a("IfcSite"):
                out["site_name"] = current.Name
            if current.is_a("IfcFacility"):
                out["facility_name"] = current.Name
            decomposes = getattr(current, "Decomposes", ()) or ()
            parent = None
            for rel in decomposes:
                parent = rel.RelatingObject
                break
            current = parent
    except Exception:
        pass

    try:
        global_ids = _storey_contained_global_ids(storey)
        out["index_in_storey"] = global_ids.index(element.GlobalId)
    except Exception:
        pass

    try:
        matrix = P.get_local_placement(element.ObjectPlacement)
        world_z = float(matrix[2, 3])
        storey_elev = out["storey_elevation"]
        if storey_elev is not None:
            out["relative_elevation_in_storey"] = world_z - storey_elev
    except Exception:
        pass

    return out

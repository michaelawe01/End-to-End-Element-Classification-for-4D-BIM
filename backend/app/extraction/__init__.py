"""Per-element feature extraction for BuvisDataExtractor.

Each submodule implements one of the 8 feature categories described in the
project spec. `extract_all()` runs them all against a single IFC element and
returns a flat dict of scalar/JSON-able tabular fields plus a separate dict of
numpy geometry arrays (meant for NPZ storage, not Parquet).

Every category is wrapped in its own try/except inside its submodule so that
a single missing Pset/Qto/representation never aborts extraction for the
other 7 categories - fields that cannot be computed come back as None.
"""

from __future__ import annotations

from typing import Any

import ifcopenshell

from app.extraction import (
    category as category_mod,
    fine_geometry as fine_geometry_mod,
    geometry as geometry_mod,
    hierarchy as hierarchy_mod,
    location as location_mod,
    properties as properties_mod,
    quantities as quantities_mod,
    relationships as relationships_mod,
)


def extract_all(
    ifc_file: ifcopenshell.file, element, context: dict[str, Any] | None = None, shape=None,
) -> dict[str, Any]:
    """Returns {"tabular": {...flat fields...}, "geometry_arrays": {...np arrays...}}.

    `context` optionally carries model-level info (ground elevation, overall
    bounding envelope) used by the Location category; see app/session.py.

    `shape` lets a caller that already has this element's shape (e.g. from a
    warmed ModelSession.shape_cache, built via the fast multi-threaded
    geom.iterator) pass it straight in instead of paying for a second,
    single-threaded create_shape() call per element - the difference between
    "every element's shape gets built once, fast" and "built twice, the
    second time slowly," which compounds badly over a few thousand elements.
    """

    if shape is None:
        shape = geometry_mod.try_create_shape(element)

    tabular: dict[str, Any] = {}
    geometry_arrays: dict[str, Any] = {}

    tabular.update(category_mod.extract_category(element))

    geom_features, geom_arrays = geometry_mod.extract_geometry(shape)
    tabular.update(geom_features)
    geometry_arrays.update(geom_arrays)

    tabular.update(quantities_mod.extract_quantities(element))
    tabular.update(properties_mod.extract_properties(element))
    tabular.update(hierarchy_mod.extract_hierarchy(ifc_file, element))
    tabular.update(relationships_mod.extract_relationships(element))
    tabular.update(location_mod.extract_location(element, shape, context))

    fine_features, fine_arrays = fine_geometry_mod.extract_fine_geometry(shape)
    tabular.update(fine_features)
    geometry_arrays.update(fine_arrays)

    return {"tabular": tabular, "geometry_arrays": geometry_arrays}

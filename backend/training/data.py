"""Shared data loading for all training scripts.

=== What's excluded from the feature matrix, and why ===

ifc_class / predefined_type / object_type / name - the *authoring tool's*
own classification. Including them would let a model trivially learn
"ifc_class == label" instead of actually using geometry/properties - which
defeats the point for exactly the elements this dataset cares most about
(ambiguous IfcMember/IfcPlate/IfcBuildingElementProxy instances, and
"Bad"-flagged elements whose nominal class doesn't match their real one).
These ARE still useful as an auxiliary signal at *inference* time (a
non-generic ifc_class is corroborating evidence) - that's handled in the
standalone package's prediction logic, not here in training.

global_id / classified_at / key / model_id / source_filename /
geometry_npz_path - bookkeeping, not signal. global_id is a random GUID
(zero predictive content by construction); classified_at/key are audit and
join keys; geometry_npz_path only exists to let build_geometry_tensors.py
locate each element's stored mesh - it's a file pointer, not a feature.

material_name / material_names / storey_name / building_name / site_name -
free-text, project-specific strings with no cross-project vocabulary (e.g.
storey naming conventions vary wildly by authoring tool/project). Tokenizing
them would mostly memorize per-project noise rather than learn anything that
transfers to a new IFC file. storey_name's actually useful signal (which
physical level, how storeys are ordered) is already captured far more
robustly by the numeric storey_elevation/relative_elevation_in_storey
columns plus the storey_ordinal extracted below - those generalize across
projects; the raw name doesn't. (index_in_storey, a per-storey ordinal
position among that storey's own elements, used to be in this list too -
removed as a feature: it's a side effect of IFC authoring/export order
within a storey, not a physical property of the element, so it was closer
to incidental noise than signal.)

=== What's included that wasn't before ===

Pset_* numeric/boolean properties (IsExternal, LoadBearing, Span, Slope,
NumberOfRiser, ThermalTransmittance, ...) are now expanded into individual
columns - see PSET_FEATURE_KEYS. These carry real domain signal (a
load-bearing, externally-exposed element with a 20m span is a strong
Beam/Girder signal no amount of geometry alone states as plainly). Only
standard "Pset_" namespaced boolean/numeric properties are used - Revit's
generic "Other.*"/"Identity Data.*"/"Dimensions.*" buckets are skipped
(the Dimensions.* ones just duplicate our own geom_volume/geom_surface_area,
less reliably; the rest are the same authoring-tool-typing leakage as
ifc_class under a different name). Free-text Pset values like "Reference"
catalog codes are skipped too - high-cardinality, project-specific, don't
generalize. Only keys appearing >=10 times in the live dataset are kept, to
avoid building near-all-null columns from one-off properties.

Every numeric column (base + Pset) gets a companion "<col>_missing"
indicator before its nulls are filled with 0 - this matters because for
several of these fields (qto_width/height/depth in particular) a genuine 0
and "this authoring tool didn't report it" are very different things, and
collapsing them to the same value without a flag would let the model
quietly confuse "small" with "unknown".
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from app.config import DATASET_DIR

NUMERIC_COLS = [
    "geom_vertex_count", "geom_edge_count", "geom_face_count", "geom_surface_area", "geom_volume",
    "geom_obb_length", "geom_obb_width", "geom_obb_height",
    "geom_aspect_length_width", "geom_aspect_width_height", "geom_aspect_length_height",
    "geom_aabb_dx", "geom_aabb_dy", "geom_aabb_dz",
    "qto_length", "qto_width", "qto_height", "qto_depth",
    "qto_gross_area", "qto_net_area", "qto_gross_volume", "qto_net_volume", "qto_perimeter",
    "material_layer_count", "material_total_thickness",
    "storey_elevation", "relative_elevation_in_storey",
    "opening_count", "connection_count",
    "elevation_above_ground", "envelope_fraction_x", "envelope_fraction_y", "envelope_fraction_z",
    "fine_geom_sampled_faces",
]
BOOL_COLS = ["geom_is_watertight", "fills_opening", "has_openings"]
CATEGORICAL_COLS = ["geom_shape_type", "geom_orientation"]  # genuine derived signals, not leaky
CATEGORICAL_VALUES = {
    "geom_shape_type": ["elongated", "planar", "blocky", "unknown"],
    "geom_orientation": ["vertical", "horizontal", "other", "unknown"],
}
LABEL_LEAKY_COLS = ["ifc_class", "predefined_type", "object_type", "name"]  # excluded - see module docstring

# Discovered from the live dataset (scripts/inspect_psets.py-style scan):
# standard "Pset_" numeric/boolean properties occurring >=10 times. Split by
# type since they need different null-fill strategies.
PSET_BOOL_KEYS = [
    "Pset_SlabCommon.IsExternal", "Pset_BuildingElementProxyCommon.IsExternal",
    "Pset_SlabCommon.LoadBearing", "Pset_BeamCommon.IsExternal", "Pset_BeamCommon.LoadBearing",
    "Pset_WallCommon.LoadBearing", "Pset_WallCommon.IsExternal", "Pset_WallCommon.ExtendToStructure",
    "Pset_WindowCommon.IsExternal", "Pset_ColumnCommon.IsExternal", "Pset_DoorCommon.IsExternal",
    "Pset_ColumnCommon.LoadBearing",
]
PSET_NUMERIC_KEYS = [
    "Pset_SlabCommon.PitchAngle", "Pset_BeamCommon.Span", "Pset_BeamCommon.Slope", "Pset_BeamCommon.Roll",
    "Pset_StairFlightCommon.NosingLength", "Pset_StairFlightCommon.NumberOfRiser",
    "Pset_StairFlightCommon.NumberOfTreads", "Pset_StairFlightCommon.RiserHeight",
    "Pset_StairFlightCommon.TreadLength", "Pset_StairFlightCommon.TreadLengthAtOffset",
    "Pset_StairFlightCommon.WalkingLineOffset", "Pset_StairFlightCommon.TreadLengthAtInnerSide",
    "Pset_SlabCommon.ThermalTransmittance", "Pset_WallCommon.ThermalTransmittance",
    "Pset_DoorCommon.ThermalTransmittance", "Pset_StairFlightCommon.WaistThickness",
    "Pset_RoofCommon.ThermalTransmittance",
]
PSET_MIN_OCCURRENCES = 10  # documented provenance of the lists above

_CLASS_NAMES_PATH = DATASET_DIR / "training" / "class_names.json"
_FALLBACK_CLASS_NAMES = [
    "Beam", "Column", "Door", "Furniture", "Girder", "Pile", "Pile cap",
    "Roof", "Slab", "Stairs", "Wall", "Window",
]


def _load_class_names() -> list[str]:
    """The class list a training run actually used (written by
    scripts/prepare_training_set.py, already alphabetically sorted - see
    that script's compute_qualifying_classes()). Falls back to the old
    hardcoded list only if no run has ever written the file yet (e.g. a
    fresh checkout before scripts/prepare_training_set.py has run once)."""
    if _CLASS_NAMES_PATH.exists():
        return json.loads(_CLASS_NAMES_PATH.read_text())
    print(
        f"WARNING: {_CLASS_NAMES_PATH} not found - falling back to the hardcoded "
        f"default class list. Run scripts/prepare_training_set.py to generate it "
        f"from the live dataset."
    )
    return list(_FALLBACK_CLASS_NAMES)


CLASS_NAMES = _load_class_names()

_STOREY_ORDINAL_RE = re.compile(r"-?\d+")


def load_tabular_frame(parquet_path: Path) -> pd.DataFrame:
    return pd.read_parquet(parquet_path)


def _extract_pset_value(psets_json: str | None, pset_prop_key: str):
    if not psets_json:
        return None
    try:
        psets = json.loads(psets_json)
    except (TypeError, ValueError):
        return None
    pset_name, prop_name = pset_prop_key.split(".", 1)
    return psets.get(pset_name, {}).get(prop_name)


def _extract_storey_ordinal(storey_name) -> float | None:
    """Pulls the first integer out of a storey name ("Level 3" -> 3.0,
    "L-1" -> -1.0). A weak but generalizable ordinal signal - used
    alongside, not instead of, the numeric elevation columns."""
    if not isinstance(storey_name, str):
        return None
    m = _STOREY_ORDINAL_RE.search(storey_name)
    return float(m.group()) if m else None


def _with_missing_indicator(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    missing = numeric.isna().astype(float)
    missing.columns = [f"{c}_missing" for c in cols]
    return numeric.fillna(0.0), missing


def build_feature_matrix(df: pd.DataFrame, fit_scaler: StandardScaler | None = None):
    """Returns (X: float32 ndarray, scaler, feature_names). Fits a new
    StandardScaler if fit_scaler is None, otherwise reuses the provided one
    (for test/inference data, so it's scaled consistently with training)."""
    df = df.copy()
    df["storey_ordinal"] = df["storey_name"].apply(_extract_storey_ordinal)

    pset_cols = {}
    for key in PSET_BOOL_KEYS + PSET_NUMERIC_KEYS:
        col_name = "pset_" + key.replace(".", "_")
        pset_cols[col_name] = df["psets_json"].apply(lambda pj, k=key: _extract_pset_value(pj, k))
    pset_df = pd.DataFrame(pset_cols, index=df.index)

    numeric_source = df[NUMERIC_COLS + ["storey_ordinal"]].copy()
    for key in PSET_NUMERIC_KEYS:
        col_name = "pset_" + key.replace(".", "_")
        numeric_source[col_name] = pset_df[col_name]

    numeric, missing = _with_missing_indicator(numeric_source, list(numeric_source.columns))

    bool_source = df[BOOL_COLS].copy()
    for key in PSET_BOOL_KEYS:
        col_name = "pset_" + key.replace(".", "_")
        bool_source[col_name] = pset_df[col_name]
    boolean = bool_source.fillna(False).astype(float)

    categorical_parts = []
    for col in CATEGORICAL_COLS:
        values = df[col].fillna("unknown")
        for v in CATEGORICAL_VALUES[col]:
            categorical_parts.append(pd.Series((values == v).astype(float), name=f"{col}_{v}"))
    categorical = pd.concat(categorical_parts, axis=1)

    combined = pd.concat([numeric, missing, boolean, categorical], axis=1)
    X = combined.to_numpy(dtype=np.float32)

    if fit_scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)
    else:
        scaler = fit_scaler
        X = scaler.transform(X).astype(np.float32)

    return X, scaler, list(combined.columns)


def split_by_key(df: pd.DataFrame, train_keys: set[str], test_keys: set[str]):
    train_df = df[df["key"].isin(train_keys)].sort_values("key").reset_index(drop=True)
    test_df = df[df["key"].isin(test_keys)].sort_values("key").reset_index(drop=True)
    return train_df, test_df


def make_label_encoder() -> LabelEncoder:
    le = LabelEncoder()
    le.fit(CLASS_NAMES)
    return le

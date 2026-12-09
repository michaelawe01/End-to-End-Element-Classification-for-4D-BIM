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

material_name / material_names / storey_name / building_name / site_name /
facility_name - free-text, project-specific strings with no cross-project
vocabulary (e.g. storey naming conventions vary wildly by authoring
tool/project). Tokenizing them would mostly memorize per-project noise
rather than learn anything that transfers to a new IFC file. storey_name's
actually useful signal (which physical level, how storeys are ordered) is
already captured far more robustly by the numeric
storey_elevation/relative_elevation_in_storey columns plus the
storey_ordinal extracted below - those generalize across projects; the raw
name doesn't. (index_in_storey, a per-storey ordinal position among that
storey's own elements, used to be in this list too - removed as a feature:
it's a side effect of IFC authoring/export order within a storey, not a
physical property of the element, so it was closer to incidental noise than
signal.)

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

container_type (the IFC class of an element's immediate spatial container,
e.g. "IfcBuildingStorey" vs. "IfcBridgePart"/"IfcRoadPart" for IFC4.3
infrastructure models) is a genuine, non-leaky structural signal - unlike
ifc_class/predefined_type/object_type, it describes the *container*, not
the element itself, and this dataset spans both buildings and
bridge/infrastructure projects (Pier/Pier cap/Abutement/Girder only ever
appear in the latter). Low cardinality (6 observed values), one-hot encoded
like geom_shape_type/geom_orientation.

fine_normal_vertical_frac / fine_normal_horizontal_frac / fine_normal_planarity
are area-weighted descriptors of the per-face surface-normal distribution
(backfilled from each element's already-cached fine_face_normals/areas
arrays - see scripts/backfill_fine_geometry_features.py): what fraction of
surface area faces mostly up/down vs. mostly sideways, and how tightly
clustered the normals are (low = flat plane, high = complex/curved
surface). Continuous counterparts to the existing categorical
geom_orientation/geom_shape_type, cheap to add since the underlying arrays
were already being computed and stored per element, just never read.

Every numeric column (base + Pset) gets a companion "<col>_missing"
indicator before its nulls are filled with 0 - this matters because for
several of these fields (qto_width/height/depth in particular) a genuine 0
and "this authoring tool didn't report it" are very different things, and
collapsing them to the same value without a flag would let the model
quietly confuse "small" with "unknown" - except for NO_MISSING_INDICATOR_COLS
(see below), where this dataset's own extraction pipeline never actually
leaves a null, so the flag would just be a constant.

=== Trimmed after a feature-necessity pass (scripts/analyze_feature_importance.py) ===

47 columns were dropped outright after showing at-or-below-zero
permutation importance in *every one* of the 5 tabular/classical models
(not just one model's quirk), then validated by actually retraining with
them removed and confirming no meaningful cost to either random-split
accuracy or held-out-project robustness (scripts/ablate_features.py) -
except Decision Tree's robustness, which drops ~3.8 points without them
(a single tree has no ensemble averaging to smooth over the occasional
useful split these features still buy it; documented as a known, accepted
cost since Decision Tree isn't this project's deployment candidate). Of
the 47: 19 were always-populated columns' "_missing" companions that were
structurally incapable of ever being 1 (see NO_MISSING_INDICATOR_COLS), 2
were one-hot "unknown" categorical levels this dataset never actually
populates, and 26 were genuinely low-signal Pset properties (mostly
Stair-specific properties too rare - 30 Stairs elements total - to move
macro-F1 at all).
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
    # Backfilled from already-cached fine_face_normals/areas - see
    # scripts/backfill_fine_geometry_features.py and the module docstring.
    "fine_normal_vertical_frac", "fine_normal_horizontal_frac", "fine_normal_planarity",
]
# Numeric columns this dataset's extraction pipeline never actually leaves
# null (core geometry stats, always computed; the fine_normal_* trio,
# always backfilled once fine geometry is cached) - see the feature-
# necessity pass in the module docstring. Their "_missing" companion would
# just be a constant-zero column, so it's skipped entirely rather than
# generated and then dropped as a feature later.
NO_MISSING_INDICATOR_COLS = {
    "geom_vertex_count", "geom_edge_count", "geom_face_count", "geom_surface_area",
    "geom_obb_length", "geom_obb_width", "geom_obb_height",
    "geom_aspect_length_width", "geom_aspect_width_height", "geom_aspect_length_height",
    "geom_aabb_dx", "geom_aabb_dy", "geom_aabb_dz",
    "opening_count", "connection_count", "fine_geom_sampled_faces",
    "fine_normal_vertical_frac", "fine_normal_horizontal_frac", "fine_normal_planarity",
}
BOOL_COLS = ["geom_is_watertight", "fills_opening", "has_openings"]
CATEGORICAL_COLS = ["geom_shape_type", "geom_orientation", "container_type"]  # genuine derived signals, not leaky
CATEGORICAL_VALUES = {
    # "unknown" dropped from both (see feature-necessity pass above) - this
    # dataset never actually leaves geom_shape_type/geom_orientation null,
    # so that one-hot level was a constant zero column.
    "geom_shape_type": ["elongated", "planar", "blocky"],
    "geom_orientation": ["vertical", "horizontal", "other"],
    # The 6 values observed in the live dataset (scripts/inspect-style scan,
    # see module docstring) - IfcSpace shows up because spatial-structure
    # elements can themselves be labeled container_type for their own
    # children; "unknown" covers any future IFC schema's container class
    # not in this list, rather than silently zeroing out the whole feature.
    "container_type": ["IfcBuildingStorey", "IfcSpace", "IfcRoadPart", "IfcSite", "IfcBridgePart", "IfcBuilding", "unknown"],
}
LABEL_LEAKY_COLS = ["ifc_class", "predefined_type", "object_type", "name"]  # excluded - see module docstring

# Discovered from the live dataset (scripts/inspect_psets.py-style scan):
# standard "Pset_" numeric/boolean properties occurring >=10 times. Split by
# type since they need different null-fill strategies.
#
# Expanded via scripts/scan_pset_frequency.py's rescan (see that script for
# the exact classify/threshold rules this follows): kept properties tied to
# a specific element type with clear predictive framing (door hardware
# flags, stair geometry, railing/window/electrical specifics); skipped
# candidates that were either redundant with existing qto_*/geom_* columns
# (Pset_RoofCommon.TotalArea/ProjectedArea), too generic/ambiguous to tie to
# element type (Pset_ElementShading.Roughness, Pset_EnvironmentalImpactIndicators.*,
# Pset_ColumnCommon.Slope, Pset_MemberCommon.Slope), or narrow/multicollinear
# glazing sub-details beyond the one representative kept (IsCoated).
PSET_BOOL_KEYS = [
    "Pset_SlabCommon.IsExternal", "Pset_BuildingElementProxyCommon.IsExternal",
    "Pset_SlabCommon.LoadBearing", "Pset_BeamCommon.IsExternal", "Pset_BeamCommon.LoadBearing",
    "Pset_WallCommon.LoadBearing", "Pset_WallCommon.IsExternal", "Pset_WallCommon.ExtendToStructure",
    "Pset_WindowCommon.IsExternal", "Pset_ColumnCommon.IsExternal", "Pset_DoorCommon.IsExternal",
    "Pset_ColumnCommon.LoadBearing",
    "Pset_DoorCommon.SelfClosing", "Pset_DoorCommon.HasDrive",
    "Pset_RoofCommon.IsExternal", "Pset_RoofCommon.LoadBearing",
    "Pset_BuildingElementProxyCommon.LoadBearing",
    "Pset_ElectricalDeviceCommon.HasProtectiveEarth",
    "Pset_DoorWindowGlazingType.IsCoated",
    # Dropped after the feature-necessity pass (zero permutation importance
    # in all 5 classical models, validated by ablation - see module
    # docstring): Pset_DoorCommon.FireExit/HandicapAccessible/SmokeStop,
    # Pset_MemberCommon.IsExternal, Pset_RailingCommon.IsExternal,
    # Pset_StairCommon.FireExit/HandicapAccessible/HasNonSkidSurface/
    # IsExternal/LoadBearing, Pset_WindowCommon.FireExit.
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
    "Pset_WindowCommon.ThermalTransmittance", "Pset_WindowCommon.GlazingAreaFraction",
    "Pset_StairCommon.NumberOfRiser", "Pset_StairCommon.NumberOfTreads",
    "Pset_StairCommon.RiserHeight", "Pset_StairCommon.WalkingLineOffset",
    "Pset_StairCommon.RequiredHeadroom",
    "Pset_RailingCommon.Height",
    "Pset_FlowSegmentPipeSegment.Length", "Pset_FlowSegmentPipeSegment.InvertElevation",
    # Dropped after the feature-necessity pass (zero permutation importance
    # in all 5 classical models, validated by ablation - see module
    # docstring): Pset_StairCommon.NosingLength/ThermalTransmittance/
    # TreadLength/TreadLengthAtOffset/TreadLengthAtInnerSide/WaistThickness,
    # Pset_DoorCommon.GlazingAreaFraction/Infiltration,
    # Pset_ElectricalDeviceCommon.NumberOfPoles.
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
    flag_cols = [c for c in cols if c not in NO_MISSING_INDICATOR_COLS]
    missing = numeric[flag_cols].isna().astype(float)
    missing.columns = [f"{c}_missing" for c in flag_cols]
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

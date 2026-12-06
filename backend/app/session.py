"""In-memory IFC model sessions: parsed ifcopenshell.file handles, shape
cache, and model-level context (ground elevation / overall bounding
envelope) used by the Location feature category.

This is a single-process, single-user local tool, so a plain module-level
dict is sufficient - no need for a real cache/session store.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

import ifcopenshell
import ifcopenshell.geom as geom

from app import db, feature_cache
from app.extraction import extract_all
from app.extraction.geometry import SETTINGS, try_create_shape


@dataclass
class ModelSession:
    model_id: int
    ifc_file: ifcopenshell.file
    path: str
    shape_cache: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    elements_by_gid: dict[str, Any] = field(default_factory=dict)
    warm: bool = False
    warm_progress: int = 0
    warm_total: int = 0

    def get_element(self, global_id: str):
        el = self.elements_by_gid.get(global_id)
        if el is None:
            el = self.ifc_file.by_guid(global_id)
            self.elements_by_gid[global_id] = el
        return el

    def get_shape(self, element):
        gid = getattr(element, "GlobalId", None)
        if gid is not None and gid in self.shape_cache:
            return self.shape_cache[gid]
        shape = try_create_shape(element)
        if gid is not None:
            self.shape_cache[gid] = shape
        return shape


# Ordered by recency of access (see get_session/_touch) so eviction can drop
# the least-recently-used session once the resident count exceeds the cap.
# With dozens of models uploaded in one working session, keeping every
# parsed ifcopenshell.file + shape cache resident forever grows unbounded -
# this is what the eviction below guards against.
_SESSIONS: "OrderedDict[int, ModelSession]" = OrderedDict()

# Only the model currently being viewed needs its parsed IFC + shape cache
# resident at all - every element gets persisted to the feature cache during
# warming (see _warm_session_safe below), so once that finishes there's
# nothing left for a live session to do until a cache *miss* needs one again
# (e.g. a brand-new upload mid-warm). Evicting just drops the dict entry - a
# session mid-warm when evicted finishes harmlessly in the background and its
# result is discarded, no crash - so this is safe to apply unconditionally.
_MAX_RESIDENT_SESSIONS = 1

# Warming a model's shape cache is the expensive part of registering it (it
# runs ifcopenshell's geometry iterator over every element, each shape
# computed in native OpenCASCADE code). It happens in the background so
# upload requests return immediately.
#
# This used to run 2 concurrent warms, each with its own os.cpu_count()
# (e.g. 24) iterator threads - so ~48 native threads total, all repeatedly
# re-acquiring the GIL to hand finished geometry back to Python. Measured
# directly: even after capping iterator threads to 8, letting just 2 of
# those jobs run at once (e.g. two models queued back to back, one with
# 34k+ elements) was still enough to starve the asyncio event loop for
# minutes - the server stopped answering even a plain DB-only request.
# Serialized to 1 at a time: still slower to drain a backlog of several
# uploaded models, but the server keeps answering requests throughout,
# which matters far more for a tool you're actively clicking around in.
_WARM_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="buvisdataextractor-warm")

# Threads *within* a single warm job's ifcopenshell iterator. Keep this low
# (not os.cpu_count()) even with only one job running at a time - more
# iterator threads means more frequent concurrent GIL re-acquisition
# attempts from native code, which is what actually starves the event loop
# thread, independent of how many warm *jobs* are concurrent.
_ITERATOR_THREADS = min(max(os.cpu_count() or 1, 1), 4)


def _touch(model_id: int) -> None:
    """Marks a session as most-recently-used for LRU eviction."""
    if model_id in _SESSIONS:
        _SESSIONS.move_to_end(model_id)


def _evict_if_over_capacity() -> None:
    while len(_SESSIONS) > _MAX_RESIDENT_SESSIONS:
        # Prefer evicting an already-finished session over one still
        # mid-warm, so we don't throw away in-flight CPU work; fall back to
        # the plain least-recently-used entry if everything resident is
        # still warming.
        victim_id = next((mid for mid, s in _SESSIONS.items() if s.warm), next(iter(_SESSIONS)))
        _SESSIONS.pop(victim_id, None)


def register_session(model_id: int, ifc_file: ifcopenshell.file, path: str) -> ModelSession:
    """Registers the session instantly (cheap) and schedules the expensive
    geometry pre-warm in the background. Per-element requests made before
    warming finishes still work correctly - they just compute that one
    element's shape on demand instead of hitting a warm cache."""
    session = ModelSession(model_id=model_id, ifc_file=ifc_file, path=path)
    _SESSIONS[model_id] = session
    _touch(model_id)
    _evict_if_over_capacity()
    _WARM_POOL.submit(_warm_session_safe, session)
    return session


def _warm_session_safe(session: ModelSession) -> None:
    try:
        _compute_model_context(session)
        _extract_and_cache_all(session)
    finally:
        # Not every IfcElement has a representation (openings, some
        # containers), so the iterator can yield fewer shapes than
        # warm_total - snap progress to 100% on completion regardless.
        session.warm_progress = session.warm_total
        session.warm = True

    # Every element now lives in the persistent feature cache (see
    # feature_cache.py) - the parsed IFC file and in-RAM shape cache served
    # their purpose for this one-time pass and don't need to stay resident.
    # Dropping immediately, rather than waiting for LRU eviction, means a
    # model is only ever "in operation" for the duration of its own
    # extraction, not indefinitely afterward.
    drop_session(session.model_id)


def _extract_and_cache_all(session: ModelSession) -> None:
    """Runs full feature extraction (not just the geometry pass above) for
    every element whose shape was just warmed, and persists the result to
    the feature cache - this is what lets classify/browse skip opening the
    IFC file entirely afterward. Reuses the shapes already computed by
    _compute_model_context rather than re-triangulating them."""
    model_filename = Path(session.path).name
    for guid, shape in list(session.shape_cache.items()):
        element = session.get_element(guid)
        if element is None:
            continue
        try:
            result = extract_all(session.ifc_file, element, context=session.context, shape=shape)
            feature_cache.put(session.model_id, guid, model_filename, result["tabular"], result["geometry_arrays"])
        except Exception:
            # One element's extraction failing (bad geometry, missing pset,
            # etc.) shouldn't abort caching for the rest of the model.
            continue

    # Not every IfcElement has a representation (openings, some containers),
    # so the cached row count never equals models.element_count for most
    # models - an explicit "done" flag is the real completion signal (see
    # app/api/models.py _decorate), rather than comparing counts that can
    # never match.
    db.mark_model_cache_complete(session.model_id)


def get_session(model_id: int) -> Optional[ModelSession]:
    s = _SESSIONS.get(model_id)
    if s is not None:
        _touch(model_id)
    return s


def drop_session(model_id: int) -> None:
    _SESSIONS.pop(model_id, None)


def _compute_model_context(session: ModelSession) -> None:
    """Uses ifcopenshell's multi-threaded C++ geometry iterator to process
    every element's shape in one pass - orders of magnitude faster than
    calling create_shape() one element at a time in Python. Also warms the
    shape cache so every later per-element request (classify-loop traversal,
    element detail, etc.) is a cache hit instead of a fresh OpenCASCADE call."""

    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []
    ground_candidates: list[float] = []

    try:
        for storey in session.ifc_file.by_type("IfcBuildingStorey"):
            if storey.Elevation is not None:
                ground_candidates.append(float(storey.Elevation))
    except Exception:
        pass

    try:
        session.warm_total = len(session.ifc_file.by_type("IfcElement"))
    except Exception:
        session.warm_total = 0

    try:
        iterator = geom.iterator(SETTINGS, session.ifc_file, _ITERATOR_THREADS, include=["IfcElement"])
        if iterator.initialize():
            while True:
                shape = iterator.get()
                try:
                    session.shape_cache[shape.guid] = shape
                    verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
                    if verts.shape[0]:
                        mins.append(verts.min(axis=0))
                        maxs.append(verts.max(axis=0))
                except Exception:
                    pass
                session.warm_progress += 1
                if not iterator.next():
                    break
    except Exception:
        # Fall back to the slower one-by-one path if the iterator setup fails
        # for any reason (e.g. an unsupported geometry library).
        session.warm_progress = 0
        for element in session.ifc_file.by_type("IfcElement"):
            shape = session.get_shape(element)
            session.warm_progress += 1
            if shape is None:
                continue
            try:
                verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
                if verts.shape[0]:
                    mins.append(verts.min(axis=0))
                    maxs.append(verts.max(axis=0))
            except Exception:
                continue

    context: dict[str, Any] = {
        "ground_elevation": min(ground_candidates) if ground_candidates else None,
        "model_bbox_min": None,
        "model_bbox_max": None,
    }
    if mins and maxs:
        bbox_min = np.min(np.stack(mins), axis=0)
        bbox_max = np.max(np.stack(maxs), axis=0)
        context["model_bbox_min"] = bbox_min.tolist()
        context["model_bbox_max"] = bbox_max.tolist()
        if context["ground_elevation"] is None:
            context["ground_elevation"] = float(bbox_min[2])

    session.context = context

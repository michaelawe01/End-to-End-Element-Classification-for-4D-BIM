"""In-memory IFC model sessions: parsed ifcopenshell.file handles, shape
cache, and model-level context (ground elevation / overall bounding
envelope) used by the Location feature category.

This is a single-process, single-user local tool, so a plain module-level
dict is sufficient - no need for a real cache/session store.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

import ifcopenshell
import ifcopenshell.geom as geom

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


_SESSIONS: dict[int, ModelSession] = {}

# Warming a model's shape cache is the expensive part of registering it (it
# runs ifcopenshell's geometry iterator over every element). It happens in
# the background so upload requests return immediately - this is what makes
# uploading several files in one batch practical. Capped at 2 concurrent
# warms so a batch of 10 uploads doesn't oversubscribe the machine with each
# model's own multi-threaded iterator competing for CPU.
_WARM_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="buvisdata-warm")


def register_session(model_id: int, ifc_file: ifcopenshell.file, path: str) -> ModelSession:
    """Registers the session instantly (cheap) and schedules the expensive
    geometry pre-warm in the background. Per-element requests made before
    warming finishes still work correctly - they just compute that one
    element's shape on demand instead of hitting a warm cache."""
    session = ModelSession(model_id=model_id, ifc_file=ifc_file, path=path)
    _SESSIONS[model_id] = session
    _WARM_POOL.submit(_warm_session_safe, session)
    return session


def _warm_session_safe(session: ModelSession) -> None:
    try:
        _compute_model_context(session)
    finally:
        # Not every IfcElement has a representation (openings, some
        # containers), so the iterator can yield fewer shapes than
        # warm_total - snap progress to 100% on completion regardless.
        session.warm_progress = session.warm_total
        session.warm = True


def get_session(model_id: int) -> Optional[ModelSession]:
    return _SESSIONS.get(model_id)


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

    num_threads = max(os.cpu_count() or 1, 1)
    try:
        iterator = geom.iterator(SETTINGS, session.ifc_file, num_threads, include=["IfcElement"])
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

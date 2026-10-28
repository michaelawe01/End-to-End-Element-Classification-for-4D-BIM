"""Elclassify reuses buvisdata-backend's feature extraction code and trained
model artifacts rather than duplicating them - this module is the one place
that knows how to find that sibling codebase, so the rest of the package
only ever imports plain names like `app.extraction` without caring where
they physically live.

Resolution order:
  1. BUVISDATA_BACKEND_PATH environment variable, if set.
  2. A `backend/` directory next to this repo's `elclassify/` folder (the
     layout this package ships in).

This is Elclassify's one acknowledged soft dependency - everything else
(registry, geometry_tensors, the CLI/server argument handling) has zero
coupling to buvisdata and would work if pointed at any other directory
providing the same `app.extraction` / `app.session` / `training.*` API.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_linked = False


def ensure_backend_on_path() -> Path:
    global _linked
    env_path = os.environ.get("BUVISDATA_BACKEND_PATH")
    if env_path:
        backend_path = Path(env_path).resolve()
    else:
        backend_path = Path(__file__).resolve().parent.parent.parent / "backend"

    if not (backend_path / "app").is_dir():
        raise RuntimeError(
            f"Could not find buvisdata's backend at {backend_path} "
            "(expected an 'app' subpackage there). Set BUVISDATA_BACKEND_PATH "
            "to point at it."
        )

    if not _linked:
        sys.path.insert(0, str(backend_path))
        _linked = True
    return backend_path

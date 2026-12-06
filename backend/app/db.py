import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from app.config import DB_PATH, MIN_MODELS_PER_CLASS, TARGET_CLASSES, UNGATED_CLASSES

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    original_name TEXT NOT NULL,
    path TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    schema_version TEXT,
    element_count INTEGER NOT NULL DEFAULT 0,
    unique_classes_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS elements (
    model_id INTEGER NOT NULL,
    global_id TEXT NOT NULL,
    ifc_class TEXT,
    predefined_type TEXT,
    name TEXT,
    object_type TEXT,
    label TEXT,
    labeled_at TEXT,
    PRIMARY KEY (model_id, global_id),
    FOREIGN KEY (model_id) REFERENCES models(id)
);

CREATE TABLE IF NOT EXISTS class_budget (
    class_name TEXT PRIMARY KEY,
    target_count INTEGER NOT NULL DEFAULT 0,
    current_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS class_model_contrib (
    class_name TEXT NOT NULL,
    model_id INTEGER NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (class_name, model_id)
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Extracted tabular features + geometry for every element, independent of
-- whether it's labeled. Populated once by the background warm pass (see
-- app/session.py) so that later classify/browse requests for this element
-- never need the source IFC file open - see app/feature_cache.py.
CREATE TABLE IF NOT EXISTS element_feature_cache (
    model_id INTEGER NOT NULL,
    global_id TEXT NOT NULL,
    tabular_json TEXT NOT NULL,
    mesh_npz_path TEXT NOT NULL,
    extracted_at TEXT NOT NULL,
    PRIMARY KEY (model_id, global_id)
);

-- Marks a model's one-time extraction pass as fully done. Not every
-- IfcElement has a geometry representation (openings, some containers), so
-- "cached row count == models.element_count" is never true for most models -
-- this explicit flag is the real completion signal instead.
CREATE TABLE IF NOT EXISTS model_cache_status (
    model_id INTEGER PRIMARY KEY,
    completed_at TEXT NOT NULL
);
"""


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # Default rollback-journal mode serializes all readers behind any writer
    # (and vice versa) for the duration of a transaction - with a new
    # connection opened per request and reads/writes interleaving constantly
    # (classify calls vs. list/status calls), that meant ordinary reads could
    # queue up for the full 5s busy_timeout. WAL lets readers proceed
    # concurrently with a single writer instead of blocking on it.
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db():
    with _connect() as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
        for cls in TARGET_CLASSES:
            conn.execute(
                "INSERT OR IGNORE INTO class_budget (class_name, target_count, current_count) "
                "VALUES (?, 0, 0)",
                (cls,),
            )
        conn.commit()


def _migrate(conn):
    """Columns added after the table already existed in deployed databases -
    CREATE TABLE IF NOT EXISTS above only helps for brand-new DBs."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(elements)")}
    if "merged_into_key" not in cols:
        # Set once an element is consumed by a merge (see app/merge.py) -
        # its value is the merged record's label key, so it's blocked from
        # being independently classified again (would double-count the same
        # geometry in the dataset: once alone, once as part of the merge).
        conn.execute("ALTER TABLE elements ADD COLUMN merged_into_key TEXT")


@contextmanager
def get_conn():
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# -------------------------------------------------------------- settings ---

def get_setting(key: str, default: str) -> str:
    with get_conn() as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def get_enforce_diversity() -> bool:
    """Whether the >= MIN_MODELS_PER_CLASS-distinct-models rule is enforced.
    Defaults on; a user without many models yet can turn it off so a class
    can fill entirely from 1-2 models instead of being stuck below target."""
    return get_setting("enforce_model_diversity", "1") == "1"


def set_enforce_diversity(value: bool):
    set_setting("enforce_model_diversity", "1" if value else "0")


# ---------------------------------------------------------------- models ---

def insert_model(filename, original_name, path, schema_version, element_count, unique_classes):
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO models (filename, original_name, path, uploaded_at, schema_version, "
            "element_count, unique_classes_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                filename,
                original_name,
                str(path),
                now_iso(),
                schema_version,
                element_count,
                json.dumps(unique_classes),
            ),
        )
        return cur.lastrowid


def get_model(model_id: int):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return dict(row) if row else None


def list_models():
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM models ORDER BY id").fetchall()
        return [dict(r) for r in rows]


def get_model_by_filename(filename: str):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE filename = ?", (filename,)).fetchone()
        return dict(row) if row else None


def delete_model_rows(model_id: int):
    with get_conn() as conn:
        conn.execute("DELETE FROM class_model_contrib WHERE model_id = ?", (model_id,))
        conn.execute("DELETE FROM elements WHERE model_id = ?", (model_id,))
        conn.execute("DELETE FROM element_feature_cache WHERE model_id = ?", (model_id,))
        conn.execute("DELETE FROM model_cache_status WHERE model_id = ?", (model_id,))
        conn.execute("DELETE FROM models WHERE id = ?", (model_id,))


# -------------------------------------------------------------- elements ---

def upsert_elements_bulk(model_id: int, elements: list[dict]):
    """elements: list of dicts with global_id, ifc_class, predefined_type, name, object_type"""
    with get_conn() as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO elements (model_id, global_id, ifc_class, predefined_type, "
            "name, object_type) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    model_id,
                    e["global_id"],
                    e.get("ifc_class"),
                    e.get("predefined_type"),
                    e.get("name"),
                    e.get("object_type"),
                )
                for e in elements
            ],
        )


def get_element_row(model_id: int, global_id: str):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM elements WHERE model_id = ? AND global_id = ?",
            (model_id, global_id),
        ).fetchone()
        return dict(row) if row else None


def mark_elements_merged(model_id: int, global_ids: list[str], merged_key: str):
    with get_conn() as conn:
        conn.executemany(
            "UPDATE elements SET merged_into_key = ? WHERE model_id = ? AND global_id = ?",
            [(merged_key, model_id, gid) for gid in global_ids],
        )


def unmark_elements_merged(model_id: int, global_ids: list[str]):
    """Frees elements back up for individual classification - called when
    the merged record that consumed them gets deleted (see
    storage.delete_label), so "merged, then undone" doesn't leave them
    permanently stuck."""
    with get_conn() as conn:
        conn.executemany(
            "UPDATE elements SET merged_into_key = NULL WHERE model_id = ? AND global_id = ?",
            [(model_id, gid) for gid in global_ids],
        )


def list_elements(model_id: int, unlabeled_only: bool = False, ifc_class: str | None = None):
    query = "SELECT * FROM elements WHERE model_id = ?"
    params: list = [model_id]
    if unlabeled_only:
        query += " AND label IS NULL"
    if ifc_class:
        query += " AND ifc_class = ?"
        params.append(ifc_class)
    query += " ORDER BY rowid"
    with get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def element_class_breakdown(model_id: int):
    """Per-ifc_class element counts for this model, plus how many of each
    are already labeled - drives the scoped-traversal class picker."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT ifc_class, "
            "COUNT(*) AS total, "
            "SUM(CASE WHEN label IS NOT NULL THEN 1 ELSE 0 END) AS labeled "
            "FROM elements WHERE model_id = ? GROUP BY ifc_class ORDER BY ifc_class",
            (model_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ------------------------------------------------------------- budgeting ---

def list_class_names() -> list[str]:
    """Ordered by rowid (insertion order), so the fixed seed order from
    TARGET_CLASSES is preserved and user-added classes append at the end -
    this is the order the Classify page's class buttons render in."""
    with get_conn() as conn:
        rows = conn.execute("SELECT class_name FROM class_budget ORDER BY rowid").fetchall()
        return [r["class_name"] for r in rows]


def add_class(name: str):
    with get_conn() as conn:
        existing_max = conn.execute("SELECT MAX(target_count) AS m FROM class_budget").fetchone()["m"] or 0
        conn.execute(
            "INSERT INTO class_budget (class_name, target_count, current_count) VALUES (?, ?, 0)",
            (name, existing_max),
        )


def delete_class(name: str):
    with get_conn() as conn:
        conn.execute("DELETE FROM class_model_contrib WHERE class_name = ?", (name,))
        conn.execute("DELETE FROM class_budget WHERE class_name = ?", (name,))


def set_all_class_targets(target: int):
    with get_conn() as conn:
        conn.execute("UPDATE class_budget SET target_count = ?", (target,))


def get_class_budgets():
    enforce_diversity = get_enforce_diversity()
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM class_budget ORDER BY class_name").fetchall()
        budgets = {r["class_name"]: dict(r) for r in rows}
        contrib_rows = conn.execute(
            "SELECT class_name, COUNT(DISTINCT model_id) AS n_models "
            "FROM class_model_contrib WHERE count > 0 GROUP BY class_name"
        ).fetchall()
        contrib_by_class = {r["class_name"]: r["n_models"] for r in contrib_rows}
        for cls, b in budgets.items():
            b["distinct_models"] = contrib_by_class.get(cls, 0)
            target = b["target_count"] or 0
            b["ungated"] = cls in UNGATED_CLASSES
            b["enforce_diversity"] = enforce_diversity
            if target <= 0:
                b["per_model_cap"] = 0
            elif enforce_diversity:
                b["per_model_cap"] = math.ceil(target / MIN_MODELS_PER_CLASS)
            else:
                # Diversity rule off - a single model may supply the whole target.
                b["per_model_cap"] = target
            b["is_full"] = (not b["ungated"]) and target > 0 and b["current_count"] >= target
        return budgets


def get_model_contribution(class_name: str, model_id: int) -> int:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT count FROM class_model_contrib WHERE class_name = ? AND model_id = ?",
            (class_name, model_id),
        ).fetchone()
        return row["count"] if row else 0


def can_classify(class_name: str, model_id: int):
    """Returns (ok: bool, reason: str|None)."""
    budgets = get_class_budgets()
    b = budgets.get(class_name)
    if b is None:
        return False, f"Unknown class '{class_name}'"
    if b["ungated"]:
        # Quality-flag classes (e.g. "Bad") are exempt from target/model-cap
        # gating - the point is to catch every misconfigured element, not to
        # balance a sample of them.
        return True, None
    target = b["target_count"] or 0
    if target <= 0:
        return False, "Dataset targets have not been configured yet"
    if b["current_count"] >= target:
        return False, f"'{class_name}' has reached its target of {target}"
    cap = b["per_model_cap"]
    current_from_model = get_model_contribution(class_name, model_id)
    if current_from_model >= cap:
        return False, (
            f"This source model already contributed {current_from_model}/{cap} allowed "
            f"'{class_name}' samples (cap enforces >= {MIN_MODELS_PER_CLASS} distinct models per class). "
            f"Upload another model to continue labeling '{class_name}', or turn off the "
            f"model-diversity requirement in settings."
        )
    return True, None


def record_classification(model_id: int, global_id: str, class_name: str):
    with get_conn() as conn:
        conn.execute(
            "UPDATE elements SET label = ?, labeled_at = ? WHERE model_id = ? AND global_id = ?",
            (class_name, now_iso(), model_id, global_id),
        )
        conn.execute(
            "UPDATE class_budget SET current_count = current_count + 1 WHERE class_name = ?",
            (class_name,),
        )
        conn.execute(
            "INSERT INTO class_model_contrib (class_name, model_id, count) VALUES (?, ?, 1) "
            "ON CONFLICT(class_name, model_id) DO UPDATE SET count = count + 1",
            (class_name, model_id),
        )


def clear_label(model_id: int, global_id: str):
    with get_conn() as conn:
        conn.execute(
            "UPDATE elements SET label = NULL, labeled_at = NULL WHERE model_id = ? AND global_id = ?",
            (model_id, global_id),
        )


def reconcile_class_counts(label_rows: list[dict]) -> dict[str, int]:
    """Recomputes class_budget.current_count and class_model_contrib.count
    directly from the deduplicated label records (storage.list_labels() -
    the real ground truth), correcting any drift the incremental
    bookkeeping in record_classification/unrecord_classification picked up
    (e.g. from model deletions touching legacy pre-model_id records).
    Returns the recomputed per-class counts."""
    counts_by_class: dict[str, int] = {}
    contrib: dict[tuple[str, int], int] = {}
    for r in label_rows:
        label = r.get("label")
        model_id = r.get("model_id")
        if not label:
            continue
        counts_by_class[label] = counts_by_class.get(label, 0) + 1
        if model_id is not None:
            key = (label, model_id)
            contrib[key] = contrib.get(key, 0) + 1

    with get_conn() as conn:
        conn.execute("UPDATE class_budget SET current_count = 0")
        for cls, count in counts_by_class.items():
            conn.execute(
                "UPDATE class_budget SET current_count = ? WHERE class_name = ?",
                (count, cls),
            )
        conn.execute("DELETE FROM class_model_contrib")
        for (cls, model_id), count in contrib.items():
            conn.execute(
                "INSERT INTO class_model_contrib (class_name, model_id, count) VALUES (?, ?, ?)",
                (cls, model_id, count),
            )
    return counts_by_class


# ------------------------------------------------------- feature cache ----

def get_feature_cache_row(model_id: int, global_id: str):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM element_feature_cache WHERE model_id = ? AND global_id = ?",
            (model_id, global_id),
        ).fetchone()
        return dict(row) if row else None


def put_feature_cache_row(model_id: int, global_id: str, tabular_json: str, mesh_npz_path: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO element_feature_cache (model_id, global_id, tabular_json, mesh_npz_path, extracted_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(model_id, global_id) DO UPDATE SET "
            "tabular_json = excluded.tabular_json, mesh_npz_path = excluded.mesh_npz_path, "
            "extracted_at = excluded.extracted_at",
            (model_id, global_id, tabular_json, mesh_npz_path, now_iso()),
        )


def count_feature_cache(model_id: int) -> int:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM element_feature_cache WHERE model_id = ?", (model_id,)
        ).fetchone()
        return row["n"]


def mark_model_cache_complete(model_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO model_cache_status (model_id, completed_at) VALUES (?, ?) "
            "ON CONFLICT(model_id) DO UPDATE SET completed_at = excluded.completed_at",
            (model_id, now_iso()),
        )


def is_model_cache_complete(model_id: int) -> bool:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM model_cache_status WHERE model_id = ?", (model_id,)
        ).fetchone()
        return row is not None


def unrecord_classification(model_id: int, global_id: str, class_name: str):
    """Used if an element is re-labeled or a label is cleared, to keep counts correct."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE class_budget SET current_count = MAX(current_count - 1, 0) WHERE class_name = ?",
            (class_name,),
        )
        conn.execute(
            "UPDATE class_model_contrib SET count = MAX(count - 1, 0) "
            "WHERE class_name = ? AND model_id = ?",
            (class_name, model_id),
        )

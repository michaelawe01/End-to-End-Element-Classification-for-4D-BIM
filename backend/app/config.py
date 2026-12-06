from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = BACKEND_ROOT / "data"
MODELS_DIR = DATA_ROOT / "models"
GEOMETRY_DIR = DATA_ROOT / "geometry"
DATASET_DIR = DATA_ROOT / "dataset"
DB_PATH = DATA_ROOT / "buvisdata.sqlite3"
LABELS_JSONL = DATASET_DIR / "labels.jsonl"
DATASET_PARQUET = DATASET_DIR / "buvisdata_dataset.parquet"

# Extracted per-element features/geometry for every element (labeled or not),
# independent of GEOMETRY_DIR (which only ever holds labeled elements and is
# keyed to the label's lifecycle, not the element's). Once an element is
# cached here, serving it no longer needs the source IFC file open at all -
# see app/feature_cache.py.
FEATURE_CACHE_DIR = DATA_ROOT / "feature_cache"

for d in (MODELS_DIR, GEOMETRY_DIR, DATASET_DIR, FEATURE_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Default class taxonomy, seeded into the class_budget table the first time
# the app starts against a fresh database (see db.init_db()). After that,
# class_budget is the live source of truth - classes can be added/removed at
# runtime via the /api/dataset/classes endpoints - this list is not re-read.
TARGET_CLASSES = [
    "Door",
    "Window",
    "Wall",
    "Slab",
    "Beam",
    "Column",
    "Pile",
    "Pile cap",
    "Pier",
    "Pier cap",
    "Footing",
    "Foundation",
    "Girder",
    "Stairs",
    "Furniture",
    "Finishing",
    "Roof",
    "Others",
    "Bad",
]

# Quality-flag classes are exempt from target/model-cap gating: "Bad" exists
# to catch misconfigured elements (e.g. a single wall spanning multiple
# storeys) wherever they occur, so artificially capping how many can be
# flagged would work against the point of having the bucket.
UNGATED_CLASSES = {"Bad"}

# A class is only allowed to fill up to its target if contributions are spread
# across at least this many distinct source models.
MIN_MODELS_PER_CLASS = 5

# Number of faces to sample for the optional "fine geometry" point/face array.
FINE_GEOMETRY_MAX_FACES = 2048

from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = BACKEND_ROOT / "data"
MODELS_DIR = DATA_ROOT / "models"
GEOMETRY_DIR = DATA_ROOT / "geometry"
DATASET_DIR = DATA_ROOT / "dataset"
DB_PATH = DATA_ROOT / "buvisdata.sqlite3"
LABELS_JSONL = DATASET_DIR / "labels.jsonl"
DATASET_PARQUET = DATASET_DIR / "buvisdata_dataset.parquet"

for d in (MODELS_DIR, GEOMETRY_DIR, DATASET_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Target classes the user classifies each element into.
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

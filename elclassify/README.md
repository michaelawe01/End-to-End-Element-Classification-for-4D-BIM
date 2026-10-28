# Elclassify

Standalone IFC element classifier. Pick any of the 15 ranked models trained
in the buvisdata project, point it at an IFC file, get a predicted class
(and confidence) for every element.

Elclassify is a separate app from **buvisdata** (the labeling/training web
app in `../backend` + `../frontend`) - it has its own package, its own CLI,
and its own HTTP server on its own port, so the two can run at the same
time without any conflict. It reuses buvisdata's feature-extraction code
and trained model artifacts (its one acknowledged soft dependency - see
`elclassify/backend_link.py`), but has no dependency on buvisdata's FastAPI
app, its SQLite database, or its frontend.

## As a library

```python
from elclassify import BuvisClassifier, list_models

for spec in list_models():
    print(spec.name, spec.test_accuracy, spec.family)

clf = BuvisClassifier("MeshFaceNet")
predictions = clf.predict_ifc("model.ifc")          # one prediction per element
summary = clf.predict_class_summary("model.ifc", target_class="Wall")
print(summary.matched_count, "/", summary.total_count, "elements are Wall")
```

## As a CLI

```
python -m elclassify.cli model.ifc --model MeshFaceNet
python -m elclassify.cli model.ifc --model LogisticRegression --class Pile
python -m elclassify.cli --list-models
```

## As an HTTP API (for plugging into other BIM software)

```
python -m uvicorn elclassify.server:app --port 8010
```

- `GET /api/models` - the 15 available models
- `POST /api/predict?model=MeshFaceNet` (multipart file upload) - predictions for every element
- `POST /api/predict-class?model=MeshFaceNet&target_class=Wall` (multipart file upload) - matches + counts

Runs on port **8010** - distinct from buvisdata's backend (8001) and
frontend (5175), so a BIM plugin, a buvisdata session, and Elclassify can
all be open at once.

## The 15 models (by test accuracy)

| Model | Family | Accuracy | Input |
|---|---|---|---|
| Logistic Regression | tabular, linear | 100.0% | 129 engineered features |
| SVM (RBF) | tabular, kernel | 100.0% | 129 engineered features |
| FusionNet | mesh + tabular fusion | 100.0% | mesh tensor + 129 features |
| Extra Trees | tabular, tree ensemble | 99.5% | 129 engineered features |
| k-NN | tabular | 99.5% | 129 engineered features |
| Random Forest | tabular, tree ensemble | 99.1% | 129 engineered features |
| MLP (sklearn) | tabular | 98.2% | 129 engineered features |
| XGBoost | tabular, boosting | 97.7% | 129 engineered features |
| LightGBM | tabular, boosting | 97.2% | 129 engineered features |
| Decision Tree | tabular, tree ensemble | 97.2% | 129 engineered features |
| Gaussian Naive Bayes | tabular | 94.9% | 129 engineered features |
| Metric Embedding + k-NN | learned metric space | 94.9% | mesh tensor -> embedding -> k-NN |
| MeshFaceNet | mesh / geometry-only | 94.0% | mesh tensor (no engineered features) |
| MeshGAT | mesh / geometry-only | 92.6% | mesh tensor (no engineered features) |
| PointEdgeNet | point cloud / geometry-only | 91.2% | point tensor (no engineered features) |

Tabular models can classify every element regardless of whether it has a
3D representation (geometry fields fall back to "missing" indicators).
Mesh/point models can only classify elements that have usable geometry -
elements without a representation come back as `predicted_class: None`.

## Setup

```
pip install -e .            # library + CLI only
pip install -e ".[server]"  # + the HTTP server
```

Requires buvisdata-backend's trained artifacts to exist at
`../backend/data/dataset/training/reports/` (or set
`BUVISDATA_BACKEND_PATH` to point elsewhere).

# Elclassify

Standalone IFC element classifier. Pick any of the 4 models
`../backend/report/report.tex` compares head-to-head, point it at an IFC
file, get a predicted class (and confidence) for every element.

Elclassify is a separate app from **BuvisDataExtractor** (the labeling/
training web app in `../backend` + `../frontend`) - it has its own package,
its own CLI, and its own HTTP server on its own port, so the two can run at
the same time without any conflict. It reuses BuvisDataExtractor's
feature-extraction code and trained model artifacts (its one acknowledged
soft dependency - see `elclassify/backend_link.py`), but has no dependency
on BuvisDataExtractor's FastAPI app, its SQLite database, or its frontend.

## As a library

```python
from elclassify import BuvisClassifier, list_models

for spec in list_models():
    print(spec.name, spec.test_accuracy, spec.family)

clf = BuvisClassifier("XGBoost")
predictions = clf.predict_ifc("model.ifc")          # one prediction per element
summary = clf.predict_class_summary("model.ifc", target_class="Wall")
print(summary.matched_count, "/", summary.total_count, "elements are Wall")
```

## As a CLI

```
python -m elclassify.cli model.ifc --model XGBoost
python -m elclassify.cli model.ifc --model ContextGNN --class Pile
python -m elclassify.cli --list-models
```

## As an HTTP API (for plugging into other BIM software)

```
python -m uvicorn elclassify.server:app --port 8010
```

- `GET /api/models` - the 4 available models
- `POST /api/predict?model=XGBoost` (multipart file upload) - predictions for every element
- `POST /api/predict-class?model=XGBoost&target_class=Wall` (multipart file upload) - matches + counts

Runs on port **8010** - distinct from BuvisDataExtractor's backend (8001)
and frontend (5173), so a BIM plugin, a BuvisDataExtractor session, and
Elclassify can all be open at once.

## The 4 models (by test accuracy, 24-class)

| Model | Family | Accuracy | Input |
|---|---|---|---|
| XGBoost | tabular, boosting | 98.70% | 146 engineered features |
| StackingEnsemble | meta-learner (RandomForest + LightGBM + XGBoost + FusionNetMV) | 98.53% | base models' class-probability vectors |
| ContextGNN | graph neural net, neighbor context | 98.36% | 146 features per element + this file's own relationship graph (6 edge sources, built live - see `predictor.py`'s `_relationship_edges`/`_grouping_edges`) |
| FusionNetMV | mesh + tabular + multi-view fusion | 98.10% | mesh tensor + 146 features + 18-view depth images (6 azimuths x 3 elevations) |

These 4 were selected as this report's headline comparison once
StackingEnsemble existed to combine RandomForest's and LightGBM's
contribution directly (both still run as StackingEnsemble's base models,
just aren't independently selectable here) and DecisionTree/MLP were
confirmed, again, to be the project's 2 weakest baselines. See
`../backend/report/report.tex` for the full comparison, including the 8
models actually trained and why 4 were dropped from the headline charts.

Tabular and graph models (XGBoost, ContextGNN) can classify every element
regardless of whether it has a 3D representation (geometry fields fall
back to "missing" indicators). FusionNetMV and StackingEnsemble can only
classify elements that have usable mesh/multiview geometry - elements
without a representation come back as `predicted_class: None`.

## Setup

```
pip install -e .            # library + CLI only
pip install -e ".[server]"  # + the HTTP server
```

Requires BuvisDataExtractor-backend's trained artifacts to exist at
`../backend/data/dataset/training/reports/` (or set
`BUVISDATA_BACKEND_PATH` to point elsewhere).

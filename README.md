# End-to-End Element Classification for 4D BIM — 4-model pipeline

This branch is a curated slice of the BuvisDataExtractor project: the data
preparation pipeline and trained checkpoints for the **4 models** that
project's model-evaluation report compares head-to-head — **XGBoost**,
**FusionNetMV**, **ContextGNN**, and **StackingEnsemble**. It does not
include the labeling/review web app (`elclassify`) or the LaTeX report
itself — just the code that turns labeled IFC elements into these 4
trained models, and the trained artifacts themselves.

## What's here

```
backend/
  app/                    # minimal support modules the scripts below import
    config.py, db.py, storage.py, feature_cache.py
  scripts/                # data preparation (IFC -> tensors/features/graph)
    prepare_training_set.py        # curates the balanced labeled pool
    build_geometry_tensors.py      # canonical train/test split + mesh tensors
    build_mv_tensors.py            # FusionNetMV's 18-view depth-image tensors
    build_relationship_graph.py    # ContextGNN's 6-edge-source relationship graph
    backfill_fine_geometry_features.py  # face-normal/planarity features
    scan_pset_frequency.py         # expanded Pset property discovery
    repair_missing_geometry_npz.py # geometry-cache integrity fix
  training/                # feature engineering + the 4 models' training code
    data.py                        # build_feature_matrix() - the 146-feature pipeline
    models_torch.py                # FusionNetMV, ContextGNN (+ shared layers)
    train_classical.py             # trains XGBoost (and RandomForest/LightGBM,
                                    # needed as StackingEnsemble's base models)
    train_geometry_torch.py        # trains FusionNetMV
    train_context_gnn.py           # trains ContextGNN
    train_stacking.py              # trains StackingEnsemble (blends the above)
    full_evaluation.py             # evaluates all 4 together on the test split
    measure_architecture_report.py # permutation importance, complexity, calibration
    analyze_feature_importance.py  # feature-necessity consensus across models
    ablate_features.py             # validates a feature trim by retraining
    evaluate.py, instrumentation.py  # shared metric/resource-monitoring helpers
  data/dataset/training/   # the actual trained artifacts (see below)
```

## Trained artifacts

| Model | Files | Test accuracy |
|---|---|---|
| **XGBoost** | `reports/XGBoost.joblib` | 98.70% |
| **FusionNetMV** | `reports/torch_gpu/FusionNetMV.pt` | 98.10% |
| **ContextGNN** | `reports/torch_gpu/ContextGNN.pt` + `element_graph.json` | 98.36% |
| **StackingEnsemble** | `reports/torch_gpu/StackingEnsemble.joblib` | 98.53% |

Each has a matching `*_metrics.json` (full per-class precision/recall/F1,
confusion matrix). `RandomForest.joblib` and `LightGBM_tabular.joblib` are
included too — not as independently-reported models, but because
StackingEnsemble's meta-learner blends their predictions with XGBoost's
and FusionNetMV's, and needs their actual fitted models present to run
inference. `class_names.json`, `manifest.json`, and
`tuned_hyperparameters.json` are the supporting metadata every script
above expects to find under `backend/data/dataset/training/`.

## Reproducing a retrain, in order

1. `scripts/prepare_training_set.py` — curate the labeled pool, write `class_names.json`.
2. `scripts/build_geometry_tensors.py` — canonical 80/20 split + mesh tensors.
3. `scripts/build_mv_tensors.py` — FusionNetMV's 18-view tensors.
4. `scripts/build_relationship_graph.py` — ContextGNN's relationship graph.
5. `training/train_classical.py` — trains XGBoost, RandomForest, LightGBM.
6. `training/train_geometry_torch.py --models fusion_mv` — trains FusionNetMV.
7. `training/train_context_gnn.py` — trains ContextGNN.
8. `training/train_stacking.py` — trains StackingEnsemble (needs steps 5–6's artifacts on disk).
9. `training/full_evaluation.py` — evaluates all 4 on the held-out test split.

## What's deliberately not here

- `elclassify/` — the standalone inference package/CLI/HTTP server built on
  top of these same artifacts.
- `report/` — the LaTeX evaluation report and its figure/table generation
  scripts (`export_report_*.py`, `build_report_data.py`,
  `build_model_documentation.py`), plus report-only measurement scripts
  scoped to a wider, superseded model lineup (`measure_robustness.py`,
  `measure_data_evaluation.py`).
- The labeling/review web app itself (`backend/app/api`, `main.py`,
  `session.py`, etc.) and the frontend — this branch is the training
  pipeline, not the app that produced the labels it trains on.

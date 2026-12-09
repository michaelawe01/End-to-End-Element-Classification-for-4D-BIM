"""Trains the stacking ensemble: a logistic-regression meta-learner over
out-of-sample predicted-class-probabilities from Random Forest, LightGBM,
XGBoost, and FusionNetMV - the 4 most structurally different strong
predictors in this report (2 tree ensembles, 1 boosting, 1 deep
mesh+tabular+multiview fusion net).

Methodology (blending, not full k-fold stacking - see caveat below):
  1. The canonical TRAIN split is further divided into meta_train (80%) and
     meta_val (20%), stratified by label, seed-matched to this codebase's
     random_state=42 convention.
  2. Random Forest, LightGBM, and XGBoost are each retrained from scratch
     on meta_train only (cheap - seconds each) so their meta_val
     predictions are genuinely out-of-sample.
  3. FusionNetMV is NOT retrained per fold here (a single GPU training run
     already takes ~2 minutes; full k-fold retraining was judged not worth
     the cost for this one ensemble slot) - its meta_val predictions reuse
     the checkpoint already trained on the FULL train split (train.py's
     saved FusionNetMV.pt). This means FusionNetMV's meta-features for
     fitting the meta-learner are mildly optimistic (meta_val was part of
     its own training data) - documented explicitly here and in the
     report, not hidden. The final TEST-set evaluation below is NOT
     affected by this caveat: every base model's test-set predictions
     come from its final, full-train-set checkpoint, exactly like every
     other model in this report.
  4. The meta-learner (multinomial LogisticRegression) is fit on
     [RF_probs | LightGBM_probs | XGBoost_probs | FusionNetMV_probs]
     (concatenated class-probability vectors, 4 x 24 = 96 meta-features)
     -> true label, using meta_val only.
  5. Final evaluation: each base model's FULL-train-set-trained checkpoint
     predicts on the real TEST split; the meta-learner combines those
     predictions for the final stacking accuracy reported in this report.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import lightgbm as lgb

from app.config import DATASET_DIR
from training.data import build_feature_matrix, load_tabular_frame, make_label_encoder, CLASS_NAMES
from training.evaluate import report_metrics
from training.full_evaluation import reindex_to_canonical
from training.models_torch import FusionNetMV
from training.train_geometry_torch import seed_everything, DEVICE, SEED

TRAINING_DIR = DATASET_DIR / "training"
REPORTS_DIR = TRAINING_DIR / "reports"
TENSOR_DIR = TRAINING_DIR / "tensors"
TORCH_REPORTS_DIR = REPORTS_DIR / "torch_gpu"

BASE_MODELS = ["RandomForest", "LightGBM_tabular", "XGBoost", "FusionNetMV"]


def load_aux_split(suffix, data_key, name):
    d = np.load(TENSOR_DIR / f"{name}_{suffix}.npz", allow_pickle=True)
    return d[data_key], d["labels"], d["keys"]


def fusionnet_mv_probs(faces, neigh, tab, views, n_classes, n_features, batch_size=64):
    model = FusionNetMV(n_features, n_classes).to(DEVICE)
    model.load_state_dict(torch.load(TORCH_REPORTS_DIR / "FusionNetMV.pt", map_location=DEVICE))
    model.eval()
    chunks = []
    with torch.no_grad():
        for s in range(0, len(faces), batch_size):
            e = min(s + batch_size, len(faces))
            logits = model(faces[s:e], neigh[s:e], tab[s:e], views[s:e])
            chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main():
    seed_everything()
    le = make_label_encoder()
    n_classes = len(CLASS_NAMES)

    df = load_tabular_frame(TRAINING_DIR / "tabular.parquet")
    faces_tr, neigh_tr, labels_tr, keys_tr = (
        np.load(TENSOR_DIR / "train.npz", allow_pickle=True)["faces"],
        np.load(TENSOR_DIR / "train.npz", allow_pickle=True)["neighbors"],
        np.load(TENSOR_DIR / "train.npz", allow_pickle=True)["labels"],
        np.load(TENSOR_DIR / "train.npz", allow_pickle=True)["keys"],
    )
    faces_te, neigh_te, labels_te, keys_te = (
        np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["faces"],
        np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["neighbors"],
        np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["labels"],
        np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["keys"],
    )
    views_tr_raw, mlabels_tr_raw, mkeys_tr_raw = load_aux_split("mv", "views", "train")
    views_te_raw, mlabels_te_raw, mkeys_te_raw = load_aux_split("mv", "views", "test")
    (views_tr,) = reindex_to_canonical(mkeys_tr_raw, keys_tr, views_tr_raw)
    (views_te,) = reindex_to_canonical(mkeys_te_raw, keys_te, views_te_raw)

    df_idx = df.set_index("key")
    tab_train_df = df_idx.loc[keys_tr].reset_index()
    tab_test_df = df_idx.loc[keys_te].reset_index()
    X_train_full, scaler, feature_names = build_feature_matrix(tab_train_df)
    X_test_full, _, _ = build_feature_matrix(tab_test_df, fit_scaler=scaler)
    y_train_full = le.transform(labels_tr)
    y_test = le.transform(labels_te)

    print(f"train: {len(y_train_full)}  test: {len(y_test)}  features: {X_train_full.shape[1]}")

    # --- carve meta_train/meta_val out of the canonical train split ---
    idx_all = np.arange(len(y_train_full))
    meta_train_idx, meta_val_idx = train_test_split(
        idx_all, test_size=0.2, random_state=SEED, stratify=y_train_full,
    )
    print(f"meta_train: {len(meta_train_idx)}  meta_val: {len(meta_val_idx)}")

    def to_t(arr, dtype=torch.float32):
        return torch.tensor(arr, dtype=dtype, device=DEVICE)

    # --- (1-2) retrain RF/LightGBM/XGBoost on meta_train, predict meta_val ---
    X_meta_train, X_meta_val = X_train_full[meta_train_idx], X_train_full[meta_val_idx]
    y_meta_train, y_meta_val = y_train_full[meta_train_idx], y_train_full[meta_val_idx]

    rf = RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    rf.fit(X_meta_train, y_meta_train)
    rf_val_probs = rf.predict_proba(X_meta_val)

    lgbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, random_state=SEED, verbosity=-1)
    lgbm.fit(X_meta_train, y_meta_train)
    lgbm_val_probs = lgbm.predict_proba(X_meta_val)

    xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=SEED, eval_metric="mlogloss")
    xgb.fit(X_meta_train, y_meta_train)
    xgb_val_probs = xgb.predict_proba(X_meta_val)

    # --- (3) FusionNetMV meta_val predictions, from the full-train checkpoint (see module docstring caveat) ---
    faces_mv = faces_tr[meta_val_idx]
    neigh_mv = neigh_tr[meta_val_idx]
    views_mv = views_tr[meta_val_idx]
    tab_mv = X_train_full[meta_val_idx]
    fnmv_val_probs = fusionnet_mv_probs(
        to_t(faces_mv), to_t(neigh_mv, torch.long), to_t(tab_mv), to_t(views_mv), n_classes, X_train_full.shape[1],
    )

    # --- (4) fit meta-learner ---
    meta_X_val = np.concatenate([rf_val_probs, lgbm_val_probs, xgb_val_probs, fnmv_val_probs], axis=1)
    meta_learner = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
    meta_learner.fit(meta_X_val, y_meta_val)

    # --- (5) final test evaluation using full-train-set base checkpoints ---
    rf_full = joblib.load(REPORTS_DIR / "RandomForest.joblib")["model"]
    lgbm_full = joblib.load(REPORTS_DIR / "LightGBM_tabular.joblib")["model"]
    xgb_full = joblib.load(REPORTS_DIR / "XGBoost.joblib")["model"]

    rf_test_probs = rf_full.predict_proba(X_test_full)
    lgbm_test_probs = lgbm_full.predict_proba(X_test_full)
    xgb_test_probs = xgb_full.predict_proba(X_test_full)
    fnmv_test_probs = fusionnet_mv_probs(
        to_t(faces_te), to_t(neigh_te, torch.long), to_t(X_test_full), to_t(views_te), n_classes, X_train_full.shape[1],
    )

    meta_X_test = np.concatenate([rf_test_probs, lgbm_test_probs, xgb_test_probs, fnmv_test_probs], axis=1)
    y_pred_test = meta_learner.predict(meta_X_test)

    report_metrics(y_test, y_pred_test, CLASS_NAMES, "StackingEnsemble", TORCH_REPORTS_DIR)
    joblib.dump(
        {"meta_learner": meta_learner, "base_models": BASE_MODELS, "feature_names": feature_names, "scaler": scaler},
        TORCH_REPORTS_DIR / "StackingEnsemble.joblib",
    )
    print(f"\nStackingEnsemble test accuracy: {(y_pred_test == y_test).mean():.4f}")


if __name__ == "__main__":
    main()

"""Renders every chart from the HTML evaluation report as a static PNG,
from the same report_data.json consolidated by build_report_data.py - so
the LaTeX report and the interactive HTML report show identical numbers,
just in two different formats.

Writes to ../report/figures/ (a top-level directory, sibling to backend/,
matching the structural separation already used for elclassify/).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from app.config import DATASET_DIR, GEOMETRY_DIR

TRAINING_DIR = DATASET_DIR / "training"
TENSOR_DIR = TRAINING_DIR / "tensors"
REPORTS_DIR = DATASET_DIR / "training" / "reports"
FIGURES_DIR = Path(__file__).resolve().parent.parent.parent / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DATA = json.loads((REPORTS_DIR / "report_data.json").read_text(encoding="utf-8"))

# same validated categorical palette as the HTML report's dataviz-skill colors
S = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
GRID = "#e1e0d9"
TEXT = "#0b0b0b"
MUTED = "#898781"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "font.size": 10, "font.family": "DejaVu Sans",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})

MODEL_LABELS = {
    "LightGBM_tabular": "LightGBM", "XGBoost": "XGBoost",
    "RandomForest": "Random Forest", "ExtraTrees": "Extra Trees", "DecisionTree": "Decision Tree",
    "LogisticRegression": "Logistic Regression", "SVM_RBF": "SVM (RBF)",
    "KNN": "k-NN", "GaussianNB": "Gaussian NB", "MLP_sklearn": "MLP (sklearn)",
    "PointEdgeNet": "PointEdgeNet", "PointNet": "PointNet", "PointNet2": "PointNet++",
    "MeshFaceNet": "MeshFaceNet", "MeshGAT": "MeshGAT",
    "VoxelCNN": "VoxelCNN", "MVCNN": "MVCNN",
    "FusionNet": "FusionNet", "MetricEmbeddingNet_KNN": "Metric Embed. + k-NN",
}
FAMILY_OF = {
    "LightGBM_tabular": "tabular_boosting", "XGBoost": "tabular_boosting",
    "RandomForest": "tabular_tree_ensemble", "ExtraTrees": "tabular_tree_ensemble", "DecisionTree": "tabular_tree_ensemble",
    "LogisticRegression": "tabular_linear_kernel", "SVM_RBF": "tabular_linear_kernel",
    "KNN": "tabular_other", "GaussianNB": "tabular_other", "MLP_sklearn": "tabular_other",
    "PointEdgeNet": "deep_point_cloud", "PointNet": "deep_point_cloud", "PointNet2": "deep_point_cloud",
    "MeshFaceNet": "deep_mesh", "MeshGAT": "deep_mesh",
    "VoxelCNN": "deep_voxel_multiview", "MVCNN": "deep_voxel_multiview",
    "FusionNet": "deep_fusion_metric", "MetricEmbeddingNet_KNN": "deep_fusion_metric",
}
FAMILY_COLOR = {
    "tabular_boosting": S[0], "tabular_tree_ensemble": S[1],
    "tabular_linear_kernel": S[2], "tabular_other": S[3],
    "deep_point_cloud": S[4], "deep_mesh": S[5],
    "deep_voxel_multiview": S[6], "deep_fusion_metric": S[7],
}

# The 9 models actually shipped in the app (BuvisDataExtractor's classify/retrain
# pipeline + elclassify's predictor) - every other model this training
# pipeline produces (XGBoost, ExtraTrees, LogisticRegression, SVM_RBF, KNN,
# GaussianNB, PointEdgeNet, PointNet, PointNet2, VoxelCNN) was part of the
# original architecture comparison but was never wired into either app, so
# this report now compares only the 9 that matter for a deployment
# decision.
IN_SCOPE_MODELS = [
    "LightGBM_tabular", "RandomForest", "DecisionTree", "MLP_sklearn",
    "MeshGAT", "MeshFaceNet", "MVCNN",
    "FusionNet", "MetricEmbeddingNet_KNN",
]
# 3-category grouping used by the leaderboard chart specifically (see
# fig_leaderboard) - a coarser cut than FAMILY_OF above, which still drives
# every other multi-model chart in this report.
GROUP_OF = {
    "LightGBM_tabular": "Ensemble-based", "RandomForest": "Ensemble-based",
    "DecisionTree": "Ensemble-based", "MLP_sklearn": "Ensemble-based",
    "MeshGAT": "Mesh-based", "MeshFaceNet": "Mesh-based", "MVCNN": "Mesh-based",
    "FusionNet": "Fusion", "MetricEmbeddingNet_KNN": "Fusion",
}
GROUP_COLOR = {"Ensemble-based": S[0], "Mesh-based": S[5], "Fusion": S[4]}

MODEL_ORDER = sorted(
    (m for m in DATA["models"].keys() if m in IN_SCOPE_MODELS),
    key=lambda m: -DATA["models"][m]["accuracy"],
)


def savefig(fig, name, tight_layout=True):
    # tight_layout=False for figures with manual fig.text()/subplots_adjust
    # positioning (e.g. fig_class_examples) - tight_layout() recomputes
    # subplot spacing and would undo that placement.
    if tight_layout:
        fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


def fig_class_balance():
    rows = DATA["data_evaluation"]["class_balance"]
    target = DATA["data_evaluation"]["training_target_per_class"]
    n_used = sum(1 for r in rows if r["used_in_training"])
    n_excluded = len(rows) - n_used
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [S[0] if r["used_in_training"] else S[5] for r in rows]
    ax.barh([r["class_name"] for r in rows][::-1], [r["labeled_count"] for r in rows][::-1], color=colors[::-1])
    ax.axvline(target, color=MUTED, linestyle="--", linewidth=1)
    ax.text(target, len(rows) - 0.3, f"target ({target})", fontsize=8, color=MUTED, ha="center")
    ax.set_xlabel("Labeled elements (ground truth)")
    ax.set_title(f"Class balance across all {len(rows)} target classes")
    handles = [plt.Rectangle((0, 0), 1, 1, color=S[0]), plt.Rectangle((0, 0), 1, 1, color=S[5])]
    ax.legend(handles, [f"used in training ({n_used} classes)", f"excluded - curatorial choice ({n_excluded} classes)"], loc="lower right", fontsize=8)
    savefig(fig, "01_class_balance.png")


def fig_target_classes_used():
    """Bar chart of the 24 trained classes only (unlike fig_class_balance,
    which plots all 32 target classes), showing the actual post-sampling
    row count each class contributed to the real training set - i.e. what
    the models were actually trained on, not the raw ground-truth label
    count."""
    rows = DATA["data_evaluation"]["training_set_class_counts"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([r["class_name"] for r in rows][::-1], [r["training_rows"] for r in rows][::-1], color=S[0])
    ax.set_xlabel("Number of Sample per class")
    ax.set_title("Distribution of Training dataset per class")
    savefig(fig, "19_target_classes_used.png")


def fig_leaderboard():
    fig, ax = plt.subplots(figsize=(8, 5))
    accs = [DATA["models"][m]["accuracy"] * 100 for m in MODEL_ORDER]
    colors = [GROUP_COLOR[GROUP_OF[m]] for m in MODEL_ORDER]
    ax.barh([MODEL_LABELS[m] for m in MODEL_ORDER][::-1], accs[::-1], color=colors[::-1])
    for i, (m, a) in enumerate(zip(MODEL_ORDER[::-1], accs[::-1])):
        ax.text(a + 0.5, i, f"{a:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 108)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    ax.legend(legend_handles, list(GROUP_COLOR.keys()), loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    savefig(fig, "02_leaderboard.png")


def fig_roc_pr():
    family_pick = {}
    for m in MODEL_ORDER:
        f = FAMILY_OF[m]
        if f not in family_pick or DATA["models"][m]["accuracy"] > DATA["models"][family_pick[f]]["accuracy"]:
            family_pick[f] = m
    roc_models = list(family_pick.values())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    classes = DATA["class_names"]
    for m in roc_models:
        d = DATA["models"][m]
        grid = np.linspace(0, 1, 60)
        tpr_avg = np.zeros_like(grid)
        for cls in classes:
            curve = d["roc_curves"][cls]
            tpr_avg += np.interp(grid, curve["fpr"], curve["tpr"])
        tpr_avg /= len(classes)
        axes[0].plot(grid, tpr_avg, label=f"{MODEL_LABELS[m]} (AUC {d['macro_roc_auc']:.3f})", color=FAMILY_COLOR[FAMILY_OF[m]], linewidth=1.8)

        prec_avg = np.zeros_like(grid)
        for cls in classes:
            curve = d["pr_curves"][cls]
            rec, prec = np.array(curve["recall"]), np.array(curve["precision"])
            order = np.argsort(rec)
            prec_avg += np.interp(grid, rec[order], prec[order])
        prec_avg /= len(classes)
        axes[1].plot(grid, prec_avg, label=f"{MODEL_LABELS[m]} (PR-AUC {d['macro_pr_auc']:.3f})", color=FAMILY_COLOR[FAMILY_OF[m]], linewidth=1.8)

    axes[0].plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves (macro one-vs-rest, best per family)")
    axes[0].legend(fontsize=6.5, loc="lower right")

    axes[1].axhline(1 / len(classes), color=MUTED, linestyle="--", linewidth=1)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves (best per family)")
    axes[1].legend(fontsize=6.5, loc="lower left")
    savefig(fig, "03_roc_pr_curves.png")


def fig_f1_heatmap():
    classes = DATA["class_names"]
    matrix = np.array([[DATA["models"][m]["per_class"][c]["f1"] for m in MODEL_ORDER] for c in classes])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(MODEL_ORDER))); ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    fig.colorbar(im, ax=ax, label="F1 score", shrink=0.8)
    ax.set_title("Per-class F1 score, by model")
    savefig(fig, "04_f1_heatmap.png")


def _pick_example_mesh(class_name: str):
    """One representative element's verts/faces for class_name - a test-set
    row (so it's an element the models were actually scored on, not one
    they trained on), picked deterministically (lowest element key)."""
    df = pd.read_parquet(TRAINING_DIR / "tabular.parquet")
    test_keys = set(np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["keys"].tolist())
    candidates = df[(df["label"] == class_name) & (df["key"].isin(test_keys))].sort_values("key")
    row = candidates.iloc[0]
    npz_path = GEOMETRY_DIR.parent / row["geometry_npz_path"]
    with np.load(npz_path) as d:
        return d["verts"], d["faces"]


def _render_mesh(ax, verts: np.ndarray, faces: np.ndarray, base_color: str):
    """Flat-shaded static render of one element's mesh - a simplified,
    non-interactive stand-in for the app's own Three.js viewers (same
    faces/verts data, same blue-ish base material), since a report figure
    doesn't need the real viewer's camera controls, just a representative
    snapshot."""
    tris = verts[faces]  # (n_faces, 3, 3)
    v1, v2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0)
    light_dir = np.array([0.4, -0.5, 0.75]); light_dir /= np.linalg.norm(light_dir)
    shade = 0.45 + 0.55 * np.clip(normals @ light_dir, 0, 1)

    base_rgb = np.array(matplotlib.colors.to_rgb(base_color))
    face_colors = np.clip(base_rgb[None, :] * shade[:, None], 0, 1)

    coll = Poly3DCollection(tris, facecolors=face_colors, edgecolor=(0, 0, 0, 0.15), linewidths=0.3)
    ax.add_collection3d(coll)

    mins, maxs = verts.min(axis=0), verts.max(axis=0)
    center, half_range = (mins + maxs) / 2, max((maxs - mins).max() / 2, 1e-6)
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-60)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_axis_off()


def fig_class_examples():
    """Representative mesh images for the 3 best- and 3 worst-performing
    classes (by macro-averaged F1 across the 9 in-scope models) - a visual
    companion to the F1 heatmap above: what does an "easy" vs. "hard"
    element actually look like, not just its score."""
    classes = DATA["class_names"]
    avg_f1 = {c: np.mean([DATA["models"][m]["per_class"][c]["f1"] for m in MODEL_ORDER]) for c in classes}
    ranked = sorted(classes, key=lambda c: -avg_f1[c])
    good, poor = ranked[:3], ranked[-3:]

    # 4-row GridSpec (banner / meshes / banner / meshes) rather than a plain
    # 2x3 grid with fig.text() banners overlaid - overlaid banners collided
    # with the row-2 subplot titles since both land at the same figure
    # height; dedicated (short) banner rows can't collide with anything.
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(4, 3, height_ratios=[0.12, 1, 0.12, 1], hspace=0.5)

    for col, cls in enumerate(good):
        ax = fig.add_subplot(gs[1, col], projection="3d")
        verts, faces = _pick_example_mesh(cls)
        _render_mesh(ax, verts, faces, S[1])
        ax.set_title(f"{cls}  (F1={avg_f1[cls]:.2f})", fontsize=10, color=S[1])
    for col, cls in enumerate(poor):
        ax = fig.add_subplot(gs[3, col], projection="3d")
        verts, faces = _pick_example_mesh(cls)
        _render_mesh(ax, verts, faces, S[5])
        ax.set_title(f"{cls}  (F1={avg_f1[cls]:.2f})", fontsize=10, color=S[5])

    for gs_row, label, color in [(0, "Best-performing classes", S[1]), (2, "Worst-performing classes", S[5])]:
        banner_ax = fig.add_subplot(gs[gs_row, :])
        banner_ax.axis("off")
        banner_ax.text(0.5, 0.5, label, ha="center", va="center", fontsize=13, weight="bold", color=color, transform=banner_ax.transAxes)
    savefig(fig, "20_class_examples.png", tight_layout=False)


def fig_confusion_matrices():
    # One representative per part (d)'s 3-category grouping (best-of-group
    # by accuracy) rather than an "overall top 3", so the 3 panels actually
    # show 3 qualitatively different error patterns instead of 2 ensemble
    # models and whichever happened to rank 3rd overall.
    picks = [
        max((m for m in MODEL_ORDER if GROUP_OF[m] == group), key=lambda m: DATA["models"][m]["accuracy"])
        for group in ["Ensemble-based", "Mesh-based", "Fusion"]
    ]
    classes = DATA["class_names"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, m in zip(axes, picks):
        cm = np.array(DATA["models"][m]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=90, fontsize=6)
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=6)
        ax.set_title(f"{MODEL_LABELS[m]} ({DATA['models'][m]['accuracy']*100:.1f}%)", fontsize=10)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j] > 0:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=5.5, color="white" if cm[i, j] > cm.max() / 2 else TEXT)
    savefig(fig, "05_confusion_matrices.png")


def fig_feature_correlation_and_importance():
    top_features = [f["feature"] for f in DATA["feature_importance"][:18]]
    all_features = DATA["feature_correlation"]["features"]
    idx = [all_features.index(f) for f in top_features if f in all_features]
    labels = [all_features[i].replace("geom_", "").replace("qto_", "").replace("pset_", "").replace("_", " ") for i in idx]
    matrix = np.array(DATA["feature_correlation"]["matrix"])[np.ix_(idx, idx)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im = axes[0].imshow(matrix, cmap="RdBu", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(labels))); axes[0].set_xticklabels(labels, rotation=90, fontsize=6)
    axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(labels, fontsize=6)
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    axes[0].set_title("Feature correlation (top 18 by importance)")

    top15 = DATA["feature_importance"][:15]
    axes[1].barh([f["feature"].replace("_", " ") for f in top15][::-1], [f["importance"] for f in top15][::-1], color=S[0])
    axes[1].set_title("LightGBM feature importance (split count, top 15)")
    axes[1].tick_params(labelsize=7)
    savefig(fig, "06_correlation_and_importance.png")


def fig_learning_curve():
    lc = DATA["learning_curve"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([p["train_fraction"] * 100 for p in lc], [p["test_accuracy"] * 100 for p in lc], "o-", color=S[0])
    ax.set_xlabel("Fraction of training data used (%)"); ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Learning curve (LightGBM)")
    savefig(fig, "08_learning_curve.png")


def fig_agreement_and_disagreement():
    names = DATA["model_agreement"]["model_names"]
    sorted_names = sorted(names, key=lambda m: -DATA["models"][m]["accuracy"])
    idx_map = [names.index(n) for n in sorted_names]
    matrix = np.array(DATA["model_agreement"]["agreement_matrix"])[np.ix_(idx_map, idx_map)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im = axes[0].imshow(matrix, cmap="Blues", vmin=0.5, vmax=1)
    axes[0].set_xticks(range(len(sorted_names))); axes[0].set_xticklabels([MODEL_LABELS[m] for m in sorted_names], rotation=90, fontsize=6)
    axes[0].set_yticks(range(len(sorted_names))); axes[0].set_yticklabels([MODEL_LABELS[m] for m in sorted_names], fontsize=6)
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    axes[0].set_title(f"Model agreement (pairwise, all {len(sorted_names)})")

    dis = DATA["model_agreement"]["per_class_disagreement_rate"]
    classes_sorted = sorted(dis.keys(), key=lambda c: -dis[c])
    axes[1].barh(classes_sorted[::-1], [dis[c] * 100 for c in classes_sorted][::-1], color=S[5])
    axes[1].set_xlabel("Disagreement rate (%)")
    axes[1].set_title("Disagreement rate by true class")
    savefig(fig, "09_agreement_disagreement.png")


def fig_calibration_curve():
    cal = DATA["lightgbm_calibration"]
    pick = ["Wall", "Door", "Column", "Slab"]
    colors = [S[0], S[5], S[2], S[1]]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1)
    for cls, c in zip(pick, colors):
        ax.plot(cal[cls]["mean_predicted"], cal[cls]["fraction_positive"], "o-", color=c, label=cls, markersize=4)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Fraction actually positive")
    ax.set_title("Calibration curve (LightGBM)")
    ax.legend(fontsize=8)
    savefig(fig, "10_calibration_curve.png")


def fig_tsne():
    tsne = DATA["tsne"]
    classes = DATA["class_names"]
    fig, ax = plt.subplots(figsize=(8, 7))
    xs, ys, labels = np.array(tsne["x"]), np.array(tsne["y"]), np.array(tsne["label"])
    markers = ["o", "^", "s", "D", "P", "X"]  # cycles every 8 classes (len(S)) - covers up to 48 classes
    for i, cls in enumerate(classes):
        mask = labels == cls
        ax.scatter(xs[mask], ys[mask], s=10, color=S[i % 8], marker=markers[i // 8], label=cls, alpha=0.75)
    ax.legend(fontsize=7, loc="upper right", markerscale=1.5, ncol=2)
    n_features = DATA["data_evaluation"]["features_excerpt"]["total_engineered_features"]
    ax.set_title(f"t-SNE projection of the {n_features}-dim tabular feature space")
    ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, "11_tsne.png")


def fig_box_plots():
    classes = DATA["class_names"]
    diversity = DATA["geometric_diversity"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, title in [(axes[0], "geom_obb_length", "OBB length"), (axes[1], "geom_aspect_length_width", "Length/width aspect ratio")]:
        box_data, box_labels = [], []
        for cls in classes:
            d = diversity.get(cls, {}).get(col)
            if d:
                box_data.append([d["min"], d["q1"], d["median"], d["q3"], d["max"]])
                box_labels.append(cls)
        stats = [{"whislo": b[0], "q1": b[1], "med": b[2], "q3": b[3], "whishi": b[4], "fliers": []} for b in box_data]
        ax.bxp(stats, showfliers=False, patch_artist=True, boxprops=dict(facecolor=S[0], alpha=0.5))
        ax.set_xticklabels(box_labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
    savefig(fig, "12_box_plots.png")


def fig_complexity_scatter():
    def param_count(m):
        c = DATA["architecture"]["complexity"][m]
        return c.get("total_params", c.get("param_count"))
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in MODEL_ORDER:
        params = param_count(m)
        acc = DATA["models"][m]["accuracy"] * 100
        ax.scatter(params, acc, color=FAMILY_COLOR[FAMILY_OF[m]], s=50, zorder=3)
        ax.annotate(MODEL_LABELS[m], (params, acc), fontsize=6.5, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (log scale, see caveat in report - not comparable across model types)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs. model complexity")
    savefig(fig, "13_complexity_scatter.png")


def fig_latency():
    timing = DATA["architecture"]["inference_timing"]
    sorted_models = sorted(MODEL_ORDER, key=lambda m: timing[m]["single_element_median_ms"])
    fig, ax = plt.subplots(figsize=(8, 7))
    medians = [timing[m]["single_element_median_ms"] for m in sorted_models]
    p95s = [timing[m]["single_element_p95_ms"] for m in sorted_models]
    colors = [FAMILY_COLOR[FAMILY_OF[m]] for m in sorted_models]
    y = np.arange(len(sorted_models))
    ax.barh(y, medians, color=colors)
    ax.scatter(p95s, y, color=MUTED, s=12, zorder=3, label="p95")
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels([MODEL_LABELS[m] for m in sorted_models], fontsize=8)
    ax.set_xlabel("Single-element latency, log scale (ms) - bar=median, dot=p95")
    ax.set_title("Inference latency")
    ax.legend(fontsize=8)
    savefig(fig, "14_inference_latency.png")


def fig_training_cost():
    # Deep nets have TWO entries in training_cost.json: a legacy Keras/CPU
    # one under the plain name, and the real one actually used in
    # production under "<name>_torch_gpu" (see train_geometry_torch.py /
    # train_metric_torch.py) - the GPU entry must win when both exist, or
    # this chart silently shows stale CPU-era numbers for every deep net
    # (caught here: FusionNet's plain entry was still its pre-retrain,
    # 129-feature-era CPU timing).
    cost = DATA.get("training_cost") or {}

    def cost_for(m):
        return cost.get(f"{m}_torch_gpu") or cost.get(m)

    available = [m for m in MODEL_ORDER if cost_for(m)]
    sorted_models = sorted(available, key=lambda m: -cost_for(m)["training_time_s"])
    fig, ax = plt.subplots(figsize=(8, 7))
    times = [cost_for(m)["training_time_s"] for m in sorted_models]
    colors = [FAMILY_COLOR[FAMILY_OF[m]] for m in sorted_models]
    ax.barh([MODEL_LABELS[m] for m in sorted_models][::-1], times[::-1], color=colors[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("Training time, log scale (s)")
    ax.set_title("Training cost - time (full instrumented retrain)")
    savefig(fig, "15_training_cost.png")


def fig_permutation_and_shap():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    perm = DATA["architecture"]["permutation_importance"]["LightGBM_tabular"][:15]
    axes[0].barh([p["feature"].replace("_", " ") for p in perm][::-1], [p["importance_mean"] for p in perm][::-1], color=S[1])
    axes[0].tick_params(labelsize=7)
    axes[0].set_title("Permutation importance (LightGBM, top 15)")

    if DATA.get("shap_lightgbm"):
        shap_top = DATA["shap_lightgbm"]["overall_top20"][:15]
        axes[1].barh([f["feature"].replace("_", " ") for f in shap_top][::-1], [f["mean_abs_shap"] for f in shap_top][::-1], color=S[4])
        axes[1].tick_params(labelsize=7)
        axes[1].set_title("SHAP mean |impact| (LightGBM, top 15)")
    savefig(fig, "16_permutation_and_shap.png")


def fig_robustness():
    rob = DATA["robustness"]
    tabular_models = [k for k in rob.keys() if k != "_meta" and k in IN_SCOPE_MODELS]
    sorted_models = sorted(tabular_models, key=lambda m: -rob[m]["accuracy_mean"])

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(sorted_models)); width = 0.35
    random_accs = [DATA["models"][m]["accuracy"] * 100 for m in sorted_models]
    proj_accs = [rob[m]["accuracy_mean"] * 100 for m in sorted_models]
    proj_stds = [rob[m]["accuracy_std"] * 100 for m in sorted_models]

    ax.bar(x - width / 2, random_accs, width, color=S[0], label="random element-level split")
    ax.bar(x + width / 2, proj_accs, width, yerr=proj_stds, capsize=3, color=S[5], label="5-fold held-out-project split")
    ax.set_xticks(x); ax.set_xticklabels([MODEL_LABELS[m] for m in sorted_models], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Robustness: random split vs. held-out-project split")
    ax.legend(fontsize=9)
    savefig(fig, "17_robustness.png")


def fig_hp_instance_comparison():
    hp = DATA.get("hp_instance_comparison")
    if not hp:
        print("  (skipping 21_hp_instance_comparison.png - hp_instance_comparison.json not found)")
        return
    instances = hp["instances"]
    x = np.arange(len(instances))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (m, accs) in enumerate(hp["models"].items()):
        ax.plot(x, [a * 100 for a in accs], "o-", color=S[i % len(S)], label=MODEL_LABELS.get(m, m), linewidth=2, markersize=6)
    ax.set_xticks(x); ax.set_xticklabels([f"Instance {i+1}" for i in range(len(instances))])
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    savefig(fig, "21_hp_instance_comparison.png")


def main():
    print(f"Writing figures to {FIGURES_DIR}")
    fig_class_balance()
    fig_target_classes_used()
    fig_leaderboard()
    fig_roc_pr()
    fig_f1_heatmap()
    fig_class_examples()
    fig_confusion_matrices()
    fig_feature_correlation_and_importance()
    # fig_leak_diagnostic() dropped: that diagnostic only ever covered
    # LogisticRegression and SVM_RBF, neither of which is in this report's
    # 9-model scope anymore.
    fig_learning_curve()
    fig_agreement_and_disagreement()
    fig_calibration_curve()
    fig_tsne()
    fig_box_plots()
    fig_complexity_scatter()
    fig_latency()
    fig_training_cost()
    fig_permutation_and_shap()
    fig_robustness()
    fig_hp_instance_comparison()
    print("done.")


if __name__ == "__main__":
    main()

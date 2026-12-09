"""Renders every chart in the evaluation report as a static PNG, from the
report_data.json consolidated by build_report_data.py - this report's
4-model comparison (XGBoost, FusionNetMV, ContextGNN, StackingEnsemble).
RandomForest/LightGBM/DecisionTree/MLP_sklearn were dropped from the
top-level comparison once StackingEnsemble existed to subsume RF/LightGBM's
contribution; all underlying evaluation data still trains on the final
146-feature set.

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
from training.full_evaluation import MODEL_FAMILY

TRAINING_DIR = DATASET_DIR / "training"
TENSOR_DIR = TRAINING_DIR / "tensors"
REPORTS_DIR = DATASET_DIR / "training" / "reports"
FIGURES_DIR = Path(__file__).resolve().parent.parent.parent / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DATA = json.loads((REPORTS_DIR / "report_data.json").read_text(encoding="utf-8"))

# same validated categorical palette as the HTML report's dataviz-skill colors
S = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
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
    "RandomForest": "Random Forest", "DecisionTree": "Decision Tree", "MLP_sklearn": "MLP (sklearn)",
    "FusionNetMV": "FusionNetMV", "ContextGNN": "ContextGNN", "StackingEnsemble": "Stacking Ensemble",
}
FAMILY_COLOR = {
    "tabular_boosting": S[0], "tabular_ensemble": S[1], "tabular_tree": S[2], "tabular_neural": S[3],
    "deep_fusion_mv": S[4], "deep_graph_context": S[5], "ensemble_meta": S[6],
}
# This report's comparison is narrowed to 4 models: XGBoost (the strongest
# standalone tabular/classical model), FusionNetMV, ContextGNN, and
# StackingEnsemble. RandomForest/LightGBM/DecisionTree/MLP are dropped from
# the top-level comparison (RandomForest and LightGBM still run as
# StackingEnsemble's base models under the hood, just not charted
# standalone). 3 coarse groups for the leaderboard chart specifically: the
# 1 remaining structurally-plain tabular model, the 2 architectures that
# give each element extra context beyond its own features (FusionNetMV's
# mesh+multiview, ContextGNN's neighbor graph), and the meta-ensemble
# built on top of 4 models (2 of which aren't charted standalone here).
IN_SCOPE_MODELS = ["XGBoost", "FusionNetMV", "ContextGNN", "StackingEnsemble"]
GROUP_OF = {
    "RandomForest": "Tabular/classical", "LightGBM_tabular": "Tabular/classical",
    "DecisionTree": "Tabular/classical", "MLP_sklearn": "Tabular/classical", "XGBoost": "Tabular/classical",
    "FusionNetMV": "Context-aware deep", "ContextGNN": "Context-aware deep",
    "StackingEnsemble": "Meta-ensemble",
}
GROUP_COLOR = {"Tabular/classical": S[0], "Context-aware deep": S[4], "Meta-ensemble": S[6]}

MODEL_ORDER = sorted(
    (m for m in DATA["models"].keys() if m in IN_SCOPE_MODELS),
    key=lambda m: -DATA["models"][m]["accuracy"],
)


def savefig(fig, name, tight_layout=True):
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
    rows = DATA["data_evaluation"]["training_set_class_counts"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([r["class_name"] for r in rows][::-1], [r["training_rows"] for r in rows][::-1], color=S[0])
    ax.set_xlabel("Number of samples per class")
    ax.set_title("Distribution of training dataset per class")
    savefig(fig, "19_target_classes_used.png")


def fig_leaderboard():
    fig, ax = plt.subplots(figsize=(8.5, 6))
    accs = [DATA["models"][m]["accuracy"] * 100 for m in MODEL_ORDER]
    colors = [GROUP_COLOR[GROUP_OF[m]] for m in MODEL_ORDER]
    labels = [MODEL_LABELS[m] for m in MODEL_ORDER]
    ax.barh(labels[::-1], accs[::-1], color=colors[::-1])
    for i, a in enumerate(accs[::-1]):
        ax.text(a + 0.5, i, f"{a:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 108)
    ax.grid(False)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    ax.legend(legend_handles, list(GROUP_COLOR.keys()), loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    savefig(fig, "02_leaderboard.png")


def fig_roc_pr():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    classes = DATA["class_names"]
    for m in MODEL_ORDER:
        d = DATA["models"][m]
        grid = np.linspace(0, 1, 60)
        tpr_avg = np.zeros_like(grid)
        for cls in classes:
            curve = d["roc_curves"][cls]
            tpr_avg += np.interp(grid, curve["fpr"], curve["tpr"])
        tpr_avg /= len(classes)
        axes[0].plot(grid, tpr_avg, label=f"{MODEL_LABELS[m]} (AUC {d['macro_roc_auc']:.3f})", color=FAMILY_COLOR[MODEL_FAMILY[m]], linewidth=1.8)

        prec_avg = np.zeros_like(grid)
        for cls in classes:
            curve = d["pr_curves"][cls]
            rec, prec = np.array(curve["recall"]), np.array(curve["precision"])
            order = np.argsort(rec)
            prec_avg += np.interp(grid, rec[order], prec[order])
        prec_avg /= len(classes)
        axes[1].plot(grid, prec_avg, label=f"{MODEL_LABELS[m]} (PR-AUC {d['macro_pr_auc']:.3f})", color=FAMILY_COLOR[MODEL_FAMILY[m]], linewidth=1.8)

    axes[0].plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves (macro one-vs-rest, all 4 compared models)")
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].axhline(1 / len(classes), color=MUTED, linestyle="--", linewidth=1)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves (all 4 compared models)")
    axes[1].legend(fontsize=7, loc="lower left")
    savefig(fig, "03_roc_pr_curves.png")


def fig_f1_heatmap():
    classes = DATA["class_names"]
    matrix = np.array([[DATA["models"][m]["per_class"][c]["f1"] for m in MODEL_ORDER] for c in classes])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(MODEL_ORDER))); ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    fig.colorbar(im, ax=ax, label="F1 score", shrink=0.8)
    ax.set_title("Per-class F1 score, by model")
    savefig(fig, "04_f1_heatmap.png")


def _pick_example_mesh(class_name: str):
    df = pd.read_parquet(TRAINING_DIR / "tabular.parquet")
    test_keys = set(np.load(TENSOR_DIR / "test.npz", allow_pickle=True)["keys"].tolist())
    candidates = df[(df["label"] == class_name) & (df["key"].isin(test_keys))].sort_values("key")
    row = candidates.iloc[0]
    npz_path = GEOMETRY_DIR.parent / row["geometry_npz_path"]
    with np.load(npz_path) as d:
        return d["verts"], d["faces"]


def _render_mesh(ax, verts: np.ndarray, faces: np.ndarray, base_color: str):
    tris = verts[faces]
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
    classes = DATA["class_names"]
    avg_f1 = {c: np.mean([DATA["models"][m]["per_class"][c]["f1"] for m in MODEL_ORDER]) for c in classes}
    ranked = sorted(classes, key=lambda c: -avg_f1[c])
    good, poor = ranked[:3], ranked[-3:]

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
    # All 4 compared models individually, one panel each - with only 4
    # models in scope there's no need to pick group representatives.
    picks = MODEL_ORDER
    classes = DATA["class_names"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 5))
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


def fig_tsne():
    tsne = DATA["tsne"]
    classes = DATA["class_names"]
    xs, ys, labels = np.array(tsne["x"]), np.array(tsne["y"]), np.array(tsne["label"])
    n_features = DATA["data_evaluation"]["features_excerpt"]["total_engineered_features"]
    markers = ["o", "^", "s", "D", "P", "X"]
    xlim = (xs.min() - 5, xs.max() + 5)
    ylim = (ys.min() - 5, ys.max() + 5)

    halves = [(classes[:12], "11a_tsne_group1.png", "classes 1-12"), (classes[12:], "11b_tsne_group2.png", "classes 13-24")]
    for group, fname, subtitle in halves:
        fig, ax = plt.subplots(figsize=(8, 7))
        for i, cls in enumerate(group):
            mask = labels == cls
            ax.scatter(xs[mask], ys[mask], s=10, color=S[i % 8], marker=markers[i // 8], label=cls, alpha=0.75)
        ax.legend(fontsize=8, loc="upper right", markerscale=1.5, ncol=2)
        ax.set_title(f"t-SNE projection of the {n_features}-dim tabular feature space ({subtitle})")
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xticks([]); ax.set_yticks([])
        savefig(fig, fname)


def fig_complexity_scatter():
    def param_count(m):
        c = DATA["architecture"]["complexity"][m]
        return c.get("total_params", c.get("param_count"))
    fig, ax = plt.subplots(figsize=(8, 6))
    for m in MODEL_ORDER:
        params = param_count(m)
        if not params:
            continue
        acc = DATA["models"][m]["accuracy"] * 100
        ax.scatter(params, acc, color=FAMILY_COLOR[MODEL_FAMILY[m]], s=50, zorder=3)
        ax.annotate(MODEL_LABELS[m], (params, acc), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (log scale, see caveat in report - not comparable across model types)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs. model complexity")
    savefig(fig, "13_complexity_scatter.png")


def fig_latency():
    timing = DATA["architecture"]["inference_timing"]
    # 3 different timing shapes to reconcile on one log axis: a real
    # per-element median (most models), ContextGNN's whole-graph-forward
    # cost (transductive - no per-element call exists), and
    # StackingEnsemble's batch-only throughput (its cost is "run 4 base
    # models then a trivial meta-learner call" - derived here as an
    # effective per-element ms from its batch throughput).
    def effective_ms(m):
        t = timing[m]
        if "single_element_median_ms" in t:
            return t["single_element_median_ms"]
        if "whole_graph_forward_mean_ms" in t:
            return t["whole_graph_forward_mean_ms"]
        return 1000.0 / t["batch_throughput_per_s"]
    sorted_models = sorted(MODEL_ORDER, key=effective_ms)
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(sorted_models))
    for i, m in enumerate(sorted_models):
        t = timing[m]
        colors = FAMILY_COLOR[MODEL_FAMILY[m]]
        if "single_element_median_ms" in t:
            ax.barh(i, t["single_element_median_ms"], color=colors)
            ax.scatter(t["single_element_p95_ms"], i, color=MUTED, s=12, zorder=3)
        else:
            ax.barh(i, effective_ms(m), color=colors, hatch="//")
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels([MODEL_LABELS[m] for m in sorted_models], fontsize=8)
    ax.set_xlabel("Latency, log scale (ms) - bar=median single-element (hatched=derived, see note), dot=p95")
    ax.set_title("Inference latency")
    savefig(fig, "14_inference_latency.png")


def fig_training_cost():
    cost = DATA.get("training_cost") or {}

    def cost_for(m):
        return cost.get(f"{m}_torch_gpu") or cost.get(m)

    available = [m for m in MODEL_ORDER if cost_for(m)]
    sorted_models = sorted(available, key=lambda m: -cost_for(m)["training_time_s"])
    fig, ax = plt.subplots(figsize=(8, 6))
    times = [cost_for(m)["training_time_s"] for m in sorted_models]
    colors = [FAMILY_COLOR[MODEL_FAMILY[m]] for m in sorted_models]
    ax.barh([MODEL_LABELS[m] for m in sorted_models][::-1], times[::-1], color=colors[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("Training time, log scale (s)")
    ax.set_title("Training cost - time (full instrumented retrain)")
    savefig(fig, "15_training_cost.png")


def fig_permutation_importance():
    perm = DATA["architecture"]["permutation_importance"]["XGBoost"][:15]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh([p["feature"].replace("_", " ") for p in perm][::-1], [p["importance_mean"] for p in perm][::-1], color=S[1])
    ax.tick_params(labelsize=7)
    ax.set_title("Permutation importance (XGBoost, top 15)")
    savefig(fig, "16_permutation_importance.png")


def fig_robustness():
    rob = DATA["robustness"]
    tabular_models = [k for k in rob.keys() if k != "_meta" and k in IN_SCOPE_MODELS]
    sorted_models = sorted(tabular_models, key=lambda m: -rob[m]["accuracy_mean"])

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(sorted_models)); width = 0.35
    random_accs = [DATA["models"][m]["accuracy"] * 100 for m in sorted_models]
    proj_accs = [rob[m]["accuracy_mean"] * 100 for m in sorted_models]
    proj_stds = [rob[m]["accuracy_std"] * 100 for m in sorted_models]

    ax.bar(x - width / 2, random_accs, width, color=S[0], label="random element-level split")
    ax.bar(x + width / 2, proj_accs, width, yerr=proj_stds, capsize=3, color=S[5], label="5-fold held-out-project split")
    ax.set_xticks(x); ax.set_xticklabels([MODEL_LABELS[m] for m in sorted_models], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Robustness: random split vs. held-out-project split")
    ax.legend(fontsize=9)
    savefig(fig, "17_robustness.png")


def main():
    print(f"Writing figures to {FIGURES_DIR}")
    fig_class_balance()
    fig_target_classes_used()
    fig_leaderboard()
    fig_roc_pr()
    fig_f1_heatmap()
    fig_class_examples()
    fig_confusion_matrices()
    fig_tsne()
    fig_complexity_scatter()
    fig_latency()
    fig_training_cost()
    fig_permutation_importance()
    fig_robustness()
    print("done.")


if __name__ == "__main__":
    main()

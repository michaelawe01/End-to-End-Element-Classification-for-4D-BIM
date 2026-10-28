"""Generates LaTeX longtable snippets from report_data.json - \\input{}'d
by report/report.tex, so every number in the LaTeX report traces back to
the exact same JSON as the HTML report and the chart figures."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATASET_DIR

REPORTS_DIR = DATASET_DIR / "training" / "reports"
TABLES_DIR = Path(__file__).resolve().parent.parent.parent / "report" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

DATA = json.loads((REPORTS_DIR / "report_data.json").read_text(encoding="utf-8"))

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
FAMILY_LABELS = {
    "tabular_boosting": "Tabular -- boosting", "tabular_tree_ensemble": "Tabular -- tree ensemble",
    "tabular_linear_kernel": "Tabular -- linear/kernel", "tabular_other": "Tabular -- instance/other",
    "deep_point_cloud": "Deep -- point cloud", "deep_mesh": "Deep -- mesh",
    "deep_voxel_multiview": "Deep -- voxel/multi-view", "deep_fusion_metric": "Deep -- fusion/metric",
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
MODEL_ORDER = sorted(DATA["models"].keys(), key=lambda m: -DATA["models"][m]["accuracy"])


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def write(name, content):
    (TABLES_DIR / name).write_text(content, encoding="utf-8")
    print(f"  wrote {name}")


def table_results():
    rows = []
    for i, m in enumerate(MODEL_ORDER, 1):
        d = DATA["models"][m]
        rows.append(f"{i} & {esc(MODEL_LABELS[m])} & {esc(FAMILY_LABELS[FAMILY_OF[m]])} & "
                     f"{d['accuracy']*100:.2f}\\% & {d['macro_precision']*100:.2f}\\% & "
                     f"{d['macro_recall']*100:.2f}\\% & {d['macro_f1']*100:.2f}\\% & {d['macro_roc_auc']:.4f} \\\\")
    write("results.tex", r"""\begin{longtable}{rlllllll}
\toprule
\# & Model & Family & Accuracy & Precision & Recall & Macro F1 & Macro AUC \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def table_complexity():
    rows = []
    for m in MODEL_ORDER:
        c = DATA["architecture"]["complexity"][m]
        params = c.get("total_params", c.get("param_count"))
        f1 = DATA["models"][m]["macro_f1"]
        eff = f1 / (params / 1e6)
        rows.append(f"{esc(MODEL_LABELS[m])} & {params:,} & {c['file_size_mb']:.2f} & {f1*100:.1f}\\% & {eff:.2f} \\\\")
    write("complexity.tex", r"""\begin{longtable}{lrrrr}
\toprule
Model & Parameters$^*$ & File size (MB) & Macro F1 & F1 per M params \\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}
{\footnotesize $^*$Not comparable across model \emph{types} -- see Section~\ref{sec:complexity}.}
""")


def table_latency():
    rows = []
    for m in MODEL_ORDER:
        t = DATA["architecture"]["inference_timing"][m]
        rows.append(f"{esc(MODEL_LABELS[m])} & {t['single_element_mean_ms']:.2f} & {t['single_element_median_ms']:.2f} & "
                     f"{t['single_element_p95_ms']:.2f} & {t['single_element_p99_ms']:.2f} & {t['batch_throughput_per_s']:.0f} \\\\")
    write("latency.tex", r"""\begin{longtable}{lrrrrr}
\toprule
Model & Mean (ms) & Median (ms) & P95 (ms) & P99 (ms) & Throughput (elem/s) \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def table_training_cost():
    cost = DATA.get("training_cost") or {}
    rows = []
    for m in MODEL_ORDER:
        if m not in cost:
            continue
        c = cost[m]
        epochs = str(c["epochs_run"]) if c.get("epochs_run") else "n/a"
        rows.append(f"{esc(MODEL_LABELS[m])} & {c['training_time_s']:.1f} & {epochs} & "
                     f"{c['peak_cpu_percent']:.0f}\\% & {c['peak_ram_mb']:.0f} \\\\")
    write("training_cost.tex", r"""\begin{longtable}{lrrrr}
\toprule
Model & Training time (s) & Epochs & Peak CPU & Peak RAM (MB) \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def table_calibration():
    rows = []
    for m in sorted(MODEL_ORDER, key=lambda m: DATA["architecture"]["calibration"][m]["expected_calibration_error"]):
        c = DATA["architecture"]["calibration"][m]
        rows.append(f"{esc(MODEL_LABELS[m])} & {c['brier_score']:.4f} & {c['log_loss']:.4f} & {c['expected_calibration_error']*100:.2f}\\% \\\\")
    write("calibration.tex", r"""\begin{longtable}{lrrr}
\toprule
Model & Brier score $\downarrow$ & Log loss $\downarrow$ & ECE $\downarrow$ \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def table_robustness():
    rob = DATA["robustness"]
    tabular_models = [k for k in rob.keys() if k != "_meta"]
    sorted_models = sorted(tabular_models, key=lambda m: -rob[m]["accuracy_mean"])
    rows = []
    for m in sorted_models:
        r = rob[m]
        random_acc = DATA["models"][m]["accuracy"] * 100
        rows.append(f"{esc(MODEL_LABELS[m])} & {random_acc:.1f}\\% & {r['accuracy_mean']*100:.1f}\\% $\\pm$ {r['accuracy_std']*100:.1f}\\% & "
                     f"{(random_acc - r['accuracy_mean']*100):.1f} pts \\\\")
    write("robustness.tex", r"""\begin{longtable}{lrrr}
\toprule
Model & Random-split accuracy & Held-out-project accuracy & Drop \\
\midrule
\endhead
""" + "\n".join(rows) + f"""
\\bottomrule
\\end{{longtable}}
{{\\footnotesize 5-fold GroupKFold by source IFC file, {rob['_meta']['n_projects']} distinct projects, {rob['_meta']['n_elements']} elements.}}
""")


def table_documentation():
    rows = []
    for m in MODEL_ORDER:
        d = DATA["model_documentation"][m]
        hp = ", ".join(f"{k}={v}" for k, v in d["hyperparameters"].items()) or "(none configurable)"
        rows.append(f"\\textbf{{{esc(MODEL_LABELS[m])}}} & {esc(d['architecture'])} & {esc(hp)} & {esc(d['input_features'])} \\\\ \\addlinespace")
    write("documentation.tex", r"""\begin{longtable}{p{2.3cm}p{5cm}p{4cm}p{4cm}}
\toprule
Model & Architecture & Hyperparameters & Input features \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def table_class_balance():
    rows = []
    for r in DATA["data_evaluation"]["class_balance"]:
        used = "yes" if r["used_in_training"] else "no"
        rows.append(f"{esc(r['class_name'])} & {r['labeled_count']} & {used} \\\\")
    write("class_balance.tex", r"""\begin{longtable}{lrl}
\toprule
Class & Labeled elements & Used in training \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def main():
    print(f"Writing tables to {TABLES_DIR}")
    table_results()
    table_complexity()
    table_latency()
    table_training_cost()
    table_calibration()
    table_robustness()
    table_documentation()
    table_class_balance()
    print("done.")


if __name__ == "__main__":
    main()

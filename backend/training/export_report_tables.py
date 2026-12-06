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
# The 9 models actually shipped in the app - see export_report_figures.py's
# IN_SCOPE_MODELS for the full rationale; kept in sync with it by hand
# since these are independent CLI scripts with no shared config module.
IN_SCOPE_MODELS = [
    "LightGBM_tabular", "RandomForest", "DecisionTree", "MLP_sklearn",
    "MeshGAT", "MeshFaceNet", "MVCNN",
    "FusionNet", "MetricEmbeddingNet_KNN",
]
MODEL_ORDER = sorted(
    (m for m in DATA["models"].keys() if m in IN_SCOPE_MODELS),
    key=lambda m: -DATA["models"][m]["accuracy"],
)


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
    # See export_report_figures.py's fig_training_cost() for why the
    # "_torch_gpu"-suffixed entry must be preferred over the plain-named one.
    cost = DATA.get("training_cost") or {}
    rows = []
    for m in MODEL_ORDER:
        c = cost.get(f"{m}_torch_gpu") or cost.get(m)
        if not c:
            continue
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
    tabular_models = [k for k in rob.keys() if k != "_meta" and k in IN_SCOPE_MODELS]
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


# Raw columns deliberately never turned into one of the 127 engineered
# features, transcribed from training/data.py's module docstring (the
# authoritative source for what's excluded and why) - not derived from
# report_data.json since that file only ever records what WAS kept.
DROPPED_RAW_COLUMNS = {
    "Authoring-tool label leakage (would let the model trivially learn \"ifc_class = answer\")":
        ["ifc_class", "predefined_type", "object_type", "name"],
    "Bookkeeping / identifiers (zero predictive content by construction)":
        ["global_id", "classified_at", "key", "model_id", "source_filename", "geometry_npz_path"],
    "Free-text, project-specific strings (don't generalize across projects)":
        ["material_name", "material_names", "storey_name", "building_name", "site_name"],
}


def table_feature_list():
    # 2 columns at \footnotesize - some of the Pset-derived names (e.g.
    # pset_Pset_StairFlightCommon_TreadLengthAtInnerSide_missing, 58 chars)
    # are long enough that 3 columns at normal size overflowed the page
    # margin; this combination was checked against the actual longest
    # names in this dataset, not just the typical ones.
    names = DATA["data_evaluation"]["features_excerpt"]["engineered_feature_names"]
    ncols = 2
    nrows = -(-len(names) // ncols)
    padded = names + [""] * (nrows * ncols - len(names))
    columns = [padded[c * nrows:(c + 1) * nrows] for c in range(ncols)]
    body_rows = [
        " & ".join(esc(columns[c][r]) for c in range(ncols)) + r" \\"
        for r in range(nrows)
    ]
    table = r"""{\footnotesize
\begin{longtable}{ll}
\toprule
\multicolumn{2}{l}{Engineered feature name (""" + str(len(names)) + r""" total)} \\
\midrule
\endhead
""" + "\n".join(body_rows) + "\n\\bottomrule\n\\end{longtable}\n}\n"

    dropped_lines = []
    for reason, cols in DROPPED_RAW_COLUMNS.items():
        items = ", ".join(f"\\texttt{{{esc(c)}}}" for c in cols)
        dropped_lines.append(f"\\textbf{{{esc(reason)}}}: {items}\\\\[0.5em]")
    dropped_block = (
        "\\colorbox{yellow!15}{\\parbox{0.93\\textwidth}{\\vspace{0.4em}\n"
        + "\n".join(dropped_lines)
        + "\n\\vspace{0.1em}}}\n"
    )
    write("feature_list.tex", table + "\n" + dropped_block)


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


def table_hp_instances():
    hp = DATA.get("hp_instance_comparison")
    if not hp:
        return
    hps = hp["instance_hyperparameters"]
    rows = []
    for group_label, instances in hps.items():
        for inst in instances:
            params = ", ".join(f"{k}={v}" for k, v in inst.items() if k != "name")
            rows.append(f"{esc(inst['name'])} & {esc(group_label)} & {esc(params)} \\\\")
    write("hp_instances.tex", r"""\begin{longtable}{p{4.2cm}p{5cm}p{6cm}}
\toprule
Instance & Applies to & Hyperparameters \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n")


def table_hp_instance_results():
    hp = DATA.get("hp_instance_comparison")
    if not hp:
        return
    instances = hp["instances"]
    rows = []
    for m, accs in hp["models"].items():
        best_idx = max(range(len(accs)), key=lambda i: accs[i])
        cells = " & ".join(
            (f"\\textbf{{{a*100:.1f}\\%}}" if i == best_idx else f"{a*100:.1f}\\%")
            for i, a in enumerate(accs)
        )
        rows.append(f"{esc(MODEL_LABELS.get(m, m))} & {cells} \\\\")
    header = " & ".join(f"Inst. {i+1}" for i in range(len(instances)))
    write("hp_instance_results.tex", r"""\begin{longtable}{l""" + "r" * len(instances) + r"""}
\toprule
Model & """ + header + r""" \\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}
{\footnotesize Bold = best instance for that model. 15-epoch runs (see caveat in text) - not comparable to this report's main leaderboard.}
""")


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
    table_feature_list()
    table_hp_instances()
    table_hp_instance_results()
    print("done.")


if __name__ == "__main__":
    main()

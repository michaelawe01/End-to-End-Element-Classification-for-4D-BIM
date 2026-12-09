"""Generates LaTeX longtable snippets from report_data.json - \\input{}'d
by report/report.tex, so every number in the LaTeX report traces back to
the exact same JSON as the chart figures."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DATASET_DIR
from training.full_evaluation import MODEL_FAMILY

REPORTS_DIR = DATASET_DIR / "training" / "reports"
TABLES_DIR = Path(__file__).resolve().parent.parent.parent / "report" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

DATA = json.loads((REPORTS_DIR / "report_data.json").read_text(encoding="utf-8"))

MODEL_LABELS = {
    "LightGBM_tabular": "LightGBM", "XGBoost": "XGBoost",
    "RandomForest": "Random Forest", "DecisionTree": "Decision Tree", "MLP_sklearn": "MLP (sklearn)",
    "FusionNetMV": "FusionNetMV", "ContextGNN": "ContextGNN", "StackingEnsemble": "Stacking Ensemble",
}
FAMILY_LABELS = {
    "tabular_boosting": "Tabular -- boosting", "tabular_ensemble": "Tabular -- bagging ensemble",
    "tabular_tree": "Tabular -- single tree", "tabular_neural": "Tabular -- neural",
    "deep_fusion_mv": "Deep -- fusion (mesh + tabular + multiview)",
    "deep_graph_context": "Deep -- graph/context", "ensemble_meta": "Meta -- stacking",
}
# This report's comparison is deliberately narrowed to 4 models: XGBoost
# (the strongest standalone tabular/classical model - see the superseded
# 8-model report for why LightGBM/RandomForest/DecisionTree/MLP were
# dropped from the top-level comparison; RandomForest and LightGBM still
# run as StackingEnsemble's base models under the hood, just not reported
# standalone here), FusionNetMV, ContextGNN, and StackingEnsemble. Which of
# these 4 elclassify actually ships is a separate deployment decision made
# after these results (see report.tex's "Deployment" section), not baked
# into this table.
IN_SCOPE_MODELS = ["XGBoost", "FusionNetMV", "ContextGNN", "StackingEnsemble"]
MODEL_ORDER = sorted(
    (m for m in DATA["models"].keys() if m in IN_SCOPE_MODELS),
    key=lambda m: -DATA["models"][m]["accuracy"],
)


def esc(s):
    s = str(s)
    s = s.replace("�", "?")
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
        rows.append(f"{i} & {esc(MODEL_LABELS[m])} & {esc(FAMILY_LABELS[MODEL_FAMILY[m]])} & "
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
        if params:
            eff = f"{f1 / (params / 1e6):.2f}"
            params_str = f"{params:,}"
        else:
            eff, params_str = "n/a", "n/a (see note)"
        size = c.get("file_size_mb")
        size_str = f"{size:.2f}" if size is not None else "n/a"
        rows.append(f"{esc(MODEL_LABELS[m])} & {params_str} & {size_str} & {f1*100:.1f}\\% & {eff} \\\\")
    write("complexity.tex", r"""\begin{longtable}{lrrrr}
\toprule
Model & Parameters$^*$ & File size (MB) & Macro F1 & F1 per M params \\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}
{\footnotesize $^*$Not comparable across model \emph{types} -- see Section~\ref{sec:complexity}. StackingEnsemble's parameters are the sum of its 4 base models plus its meta-learner.}
""")


def table_latency():
    rows = []
    for m in MODEL_ORDER:
        t = DATA["architecture"]["inference_timing"][m]
        if "single_element_mean_ms" in t:
            rows.append(f"{esc(MODEL_LABELS[m])} & {t['single_element_mean_ms']:.2f} & {t['single_element_median_ms']:.2f} & "
                         f"{t['single_element_p95_ms']:.2f} & {t['single_element_p99_ms']:.2f} & {t['batch_throughput_per_s']:.0f} \\\\")
        elif "whole_graph_forward_mean_ms" in t:
            rows.append(f"{esc(MODEL_LABELS[m])} & \\multicolumn{{4}}{{l}}{{whole-graph forward: "
                         f"{t['whole_graph_forward_mean_ms']:.1f}~ms $\\pm$ {t['whole_graph_forward_std_ms']:.1f}~ms "
                         f"({t['n_nodes']:,} nodes, transductive -- see note)}} & n/a \\\\")
        else:
            rows.append(f"{esc(MODEL_LABELS[m])} & \\multicolumn{{4}}{{l}}{{batch only, see note}} & {t.get('batch_throughput_per_s', 0):.0f} \\\\")
    write("latency.tex", r"""\begin{longtable}{lrrrrr}
\toprule
Model & Mean (ms) & Median (ms) & P95 (ms) & P99 (ms) & Throughput (elem/s) \\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}
{\footnotesize ContextGNN is transductive -- there is no per-element call, only a whole-graph forward pass; its cost is reported separately. StackingEnsemble's throughput includes running all 4 base models plus the meta-learner.}
""")


def table_training_cost():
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
{{\\footnotesize 5-fold GroupKFold by source IFC file, {rob['_meta']['n_projects']} distinct projects, {rob['_meta']['n_elements']} elements. Of this report's 4 compared models, only XGBoost has this measured directly -- see Section~\\ref{{sec:scope}} for why FusionNetMV/ContextGNN/StackingEnsemble aren't included here.}}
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


# Raw columns deliberately never turned into an engineered feature,
# transcribed from training/data.py's module docstring (the authoritative
# source for what's excluded and why) - not derived from report_data.json
# since that file only ever records what WAS kept.
DROPPED_RAW_COLUMNS = {
    "Authoring-tool label leakage (would let the model trivially learn \"ifc_class = answer\")":
        ["ifc_class", "predefined_type", "object_type", "name"],
    "Bookkeeping / identifiers (zero predictive content by construction)":
        ["global_id", "classified_at", "key", "model_id", "source_filename", "geometry_npz_path"],
    "Free-text, project-specific strings (don't generalize across projects)":
        ["material_name", "material_names", "storey_name", "building_name", "site_name"],
}


def table_feature_list():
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


def table_dataset_stats():
    ds = DATA["data_evaluation"]["dataset_stats"]
    rows = [
        ("Total labeled elements pooled for training", f"{ds['total_samples']:,}"),
        ("Distinct source IFC models", f"{ds['total_source_models']}"),
        ("Train split", f"{ds['train_count']:,}"),
        ("Test split", f"{ds['test_count']:,}"),
        ("Split method", f"{int((1 - ds['split_test_size']) * 100)}/{int(ds['split_test_size'] * 100)}, "
                          f"stratified by {ds['split_stratified_by']}, seed {ds['split_seed']}"),
    ]
    body = "\n".join(f"{esc(k)} & {esc(v)} \\\\" for k, v in rows)
    write("dataset_stats.tex", r"""\begin{tabular}{lr}
\toprule
Metric & Value \\
\midrule
""" + body + "\n\\bottomrule\n\\end{tabular}\n")


def table_source_models():
    models = DATA["data_evaluation"]["dataset_stats"]["source_models"]
    n_total = len(models)
    n_elements = sum(m["element_count"] for m in models)
    rows = [f"{esc(m['source_filename'])} & {m['element_count']:,} \\\\" for m in models]
    write("source_models.tex", r"""{\footnotesize
\begin{longtable}{p{12cm}r}
\caption{Source IFC models contributing to the pooled training/test dataset (""" + f"{n_total} models, {n_elements:,} elements" + r""").}
\label{tab:source_models}\\
\toprule
Source IFC model & Elements \\
\midrule
\endfirsthead
\multicolumn{2}{l}{\tablename~\thetable{} -- continued} \\
\toprule
Source IFC model & Elements \\
\midrule
\endhead
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n}\n")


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
    table_dataset_stats()
    table_source_models()
    table_class_balance()
    table_feature_list()
    print("done.")


if __name__ == "__main__":
    main()

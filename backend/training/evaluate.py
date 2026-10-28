import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix


def report_metrics(y_true, y_pred, class_names: list[str], model_name: str, out_dir: Path) -> dict:
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    print(f"\n=== {model_name} ===")
    print(f"accuracy: {acc:.4f}   balanced_accuracy: {bal_acc:.4f}")
    print(classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, zero_division=0,
    ))

    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model": model_name,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }
    (out_dir / f"{model_name}_metrics.json").write_text(json.dumps(result, indent=2))
    return result

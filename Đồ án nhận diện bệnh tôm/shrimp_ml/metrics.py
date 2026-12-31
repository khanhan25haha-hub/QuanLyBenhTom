from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def classification_metrics(y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "class_report": report,
        "confusion_matrix": matrix.tolist() if isinstance(matrix, np.ndarray) else matrix,
    }

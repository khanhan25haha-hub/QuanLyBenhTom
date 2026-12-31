"""Measure missed source labels and false alarms without forcing a disease."""
import numpy as np
import torch
from torch import nn

NEGATIVE_LABELS = {"Healthy", "D4_Healthy", "No_White_Spot_Annotated"}


def negative_index(classes):
    found = [i for i, name in enumerate(classes) if name in NEGATIVE_LABELS]
    if len(found) != 1:
        raise ValueError("Expected one explicit negative source label")
    return found[0]


def sensitivity_metrics(matrix, classes):
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.shape != (len(classes), len(classes)) or np.any(matrix < 0):
        raise ValueError("Invalid confusion matrix")
    negative = negative_index(classes)
    positives = [i for i in range(len(classes)) if i != negative]
    positive_n = int(matrix[positives].sum())
    negative_n = int(matrix[negative].sum())
    missed = int(matrix[positives, negative].sum())
    false_alarms = int(matrix[negative, positives].sum())
    recalls = [float(matrix[i, i] / matrix[i].sum()) for i in positives if matrix[i].sum()]
    return {
        "negative_label": classes[negative], "positive_samples": positive_n,
        "negative_samples": negative_n, "missed_as_negative": missed,
        "false_alarms": false_alarms,
        "positive_detection_recall": (positive_n - missed) / positive_n if positive_n else None,
        "positive_label_macro_recall": float(np.mean(recalls)) if recalls else None,
        "negative_specificity": (negative_n - false_alarms) / negative_n if negative_n else None,
        "meaning": "Source-label classification; D3 detects annotations, not confirmed disease.",
    }


class SensitivityLoss(nn.Module):
    """CE plus stable binary loss, increasing cost of missed positive labels."""
    def __init__(self, classes, focus):
        super().__init__()
        self.negative = negative_index(classes)
        self.positives = [i for i in range(len(classes)) if i != self.negative]
        self.focus = float(focus)
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    def forward(self, logits, target):
        ce = self.ce(logits, target)
        scores = logits.float()
        log_normalizer = torch.logsumexp(scores, dim=1)
        log_negative = scores[:, self.negative] - log_normalizer
        log_positive = torch.logsumexp(scores[:, self.positives], dim=1) - log_normalizer
        positive_target = target.ne(self.negative)
        binary = torch.where(positive_target, -log_positive, -log_negative)
        costs = torch.where(positive_target, 1.5, 1.0)
        return ce + self.focus * (binary * costs).sum() / costs.sum()

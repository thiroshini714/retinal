"""Classification metrics computed from actual predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str],
                    probs: np.ndarray | None = None) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    tn = cm.sum() - (cm.sum(axis=0) + cm.sum(axis=1) - np.diag(cm))
    fp = cm.sum(axis=0) - np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        specificity = np.nan_to_num(tn / (tn + fp))

    out: dict[str, Any] = {
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                   "specificity": float(specificity[i]), "support": int(s[i])}
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalised": cm_norm.round(6).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                                       digits=4, zero_division=0),
    }
    for avg in ("macro", "weighted"):
        ap, ar, af, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out[f"{avg}_precision"], out[f"{avg}_recall"], out[f"{avg}_f1"] = float(ap), float(ar), float(af)
    recalls = [out["per_class"][c]["recall"] for c in class_names]
    out["recall_gap_max_minus_min"] = float(max(recalls) - min(recalls))  # class-wise bias indicator
    if probs is not None and len(np.unique(y_true)) == len(class_names):
        out["macro_roc_auc_ovr"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels))
    return out


def top_confusions(cm: list[list[int]], class_names: list[str], k: int = 5) -> list[dict[str, Any]]:
    cm = np.asarray(cm)
    pairs = [(cm[i, j], class_names[i], class_names[j]) for i in range(len(cm)) for j in range(len(cm)) if i != j]
    pairs.sort(reverse=True)
    return [{"true": t, "predicted": pr, "count": int(n)} for n, t, pr in pairs[:k] if n > 0]

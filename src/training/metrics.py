"""Métricas de classificação temática: OA, AA, Macro-F1 e Kappa."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score


def compute_metrics(y_true, y_pred, n_classes: int | None = None) -> dict:
    """OA, AA (média da acurácia por classe presente em y_true), Macro-F1 e Kappa."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_classes = n_classes or int(max(y_true.max(), y_pred.max())) + 1
    labels = np.arange(n_classes)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    present = support > 0  # classes ausentes no fold não entram na AA
    per_class_acc = np.divide(np.diag(cm), support, out=np.zeros(n_classes), where=present)

    return {
        "OA": float(accuracy_score(y_true, y_pred)),
        "AA": float(per_class_acc[present].mean()),
        "MacroF1": float(f1_score(y_true, y_pred, labels=labels[present], average="macro", zero_division=0)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def format_metrics(m: dict) -> str:
    return f"OA={m['OA']:.4f} | AA={m['AA']:.4f} | MacroF1={m['MacroF1']:.4f} | Kappa={m['Kappa']:.4f}"

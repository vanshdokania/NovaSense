from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred, average_f1: str = "macro") -> dict[str, float]:
    mcc = matthews_corrcoef(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average_f1, zero_division=0
    )
    return {
        "mcc": float(mcc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }


def save_confusion_matrix(y_true, y_pred, out_path: Path, title: str = "Confusion matrix") -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.colorbar(im, ax=ax)
    classes = sorted(np.unique(np.concatenate([y_true, y_pred])))
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def metrics_row(model_name: str, split_name: str, metrics: dict[str, float]) -> dict[str, Any]:
    return {
        "model": model_name,
        "split": split_name,
        "mcc": metrics["mcc"],
        "f1_macro": metrics["f1_macro"],
        "f1_weighted": metrics["f1_weighted"],
    }


def classification_report_str(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, zero_division=0)


def pick_champion(leaderboard: pd.DataFrame, split: str = "val", metric: str = "mcc") -> str:
    """Choose best model on validation; tie-break with macro F1."""
    subset = leaderboard[leaderboard["split"] == split].copy()
    if subset.empty:
        raise ValueError(f"No rows for split={split}")
    subset = subset.sort_values([metric, "f1_macro"], ascending=False)
    return str(subset.iloc[0]["model"])

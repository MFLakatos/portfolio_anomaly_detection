"""
metrics.py — Evaluation helpers; returns plain dicts so MLflow can log them directly.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    classification_report, roc_auc_score,
    precision_score, recall_score, f1_score,
    confusion_matrix,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    """Return a flat dict suitable for mlflow.log_metrics()."""
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, scores)),
    }


def print_report(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> None:
    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"]))
    print(f"ROC-AUC: {roc_auc_score(y_true, scores):.4f}")


def plot_score_distributions(
    results: dict,
    y_test: np.ndarray,
    output_path: str | Path = "score_distributions.png",
) -> Path:
    """Plot anomaly score distributions for each model side-by-side."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, (_, scores)) in zip(axes, results.items()):
        for label, color in [(0, "#1e3a8a"), (1, "#dc2626")]:
            mask = y_test == label
            ax.hist(scores[mask], bins=60, alpha=0.55, color=color,
                    label="Normal" if label == 0 else "Anomaly", density=True)
        ax.set_title(name, fontweight="bold", fontsize=10)
        ax.set_xlabel("Anomaly Score")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle("Score Distributions by Model", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = Path(output_path)
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_comparison_bar(
    metrics_by_model: dict[str, dict],
    output_path: str | Path = "model_comparison.png",
) -> Path:
    """Bar chart comparing key metrics across all models."""
    metric_names = ["precision", "recall", "f1", "roc_auc"]
    model_names  = list(metrics_by_model.keys())
    x = np.arange(len(model_names))
    width = 0.18
    colors = ["#1e3a8a", "#0f766e", "#7c3aed", "#d97706"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (metric, color) in enumerate(zip(metric_names, colors)):
        vals = [metrics_by_model[m][metric] for m in model_names]
        ax.bar(x + i * width, vals, width, label=metric.upper(), color=color)

    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(model_names, rotation=10, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out = Path(output_path)
    plt.savefig(out, dpi=150)
    plt.close()
    return out

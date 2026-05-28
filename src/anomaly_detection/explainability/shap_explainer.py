"""
shap_explainer.py — SHAP-based explanations for anomaly detection models.
Supports TreeExplainer (IF) and KernelExplainer (model-agnostic fallback).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import mlflow


class SHAPExplainer:
    """
    Computes and logs SHAP explanations to MLflow.

    Usage:
        explainer = SHAPExplainer(model, X_train, feature_names)
        explainer.explain(X_test, y_pred, n_samples=500)
    """

    def __init__(self, model, X_train: np.ndarray, feature_names: list[str] | None = None):
        self.model         = model
        self.X_train       = X_train
        self.feature_names = feature_names or [f"f{i}" for i in range(X_train.shape[1])]
        self._explainer    = None

    def _build_explainer(self, X_background: np.ndarray):
        import shap

        # TreeExplainer is fast and exact for IF models
        if hasattr(self.model, "sklearn_model"):
            print("[SHAP] Using TreeExplainer (fast, exact).")
            self._explainer = shap.TreeExplainer(self.model.sklearn_model)
        else:
            # KernelExplainer: model-agnostic but slower
            # Use a small background sample to keep it tractable
            bg = shap.sample(X_background, 100)
            print("[SHAP] Using KernelExplainer (model-agnostic, slower).")
            self._explainer = shap.KernelExplainer(
                lambda x: self.model.score_samples(x), bg
            )

    def explain(
        self,
        X_test: np.ndarray,
        y_pred: np.ndarray | None = None,
        n_samples: int = 500,
        output_dir: str | Path = ".",
    ) -> Path:
        """Compute SHAP values, plot, and log to MLflow. Returns path to summary plot."""
        import shap

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Sub-sample for speed
        idx = np.random.choice(len(X_test), size=min(n_samples, len(X_test)), replace=False)
        X_sample = X_test[idx]

        self._build_explainer(self.X_train)
        print(f"[SHAP] Computing values for {len(X_sample)} samples ...")
        shap_values = self._explainer.shap_values(X_sample)

        # ── Summary plot ─────────────────────────────────────────────
        summary_path = output_dir / "shap_summary.png"
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values, X_sample,
            feature_names=self.feature_names,
            max_display=15,
            show=False,
        )
        plt.title("SHAP Feature Importance", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(summary_path, dpi=150)
        plt.close()
        mlflow.log_artifact(str(summary_path))

        # ── Bar plot (mean |SHAP|) ────────────────────────────────────
        bar_path = output_dir / "shap_importance_bar.png"
        plt.figure(figsize=(9, 5))
        shap.summary_plot(
            shap_values, X_sample,
            feature_names=self.feature_names,
            plot_type="bar",
            max_display=15,
            show=False,
        )
        plt.title("SHAP Mean Feature Importance", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(bar_path, dpi=150)
        plt.close()
        mlflow.log_artifact(str(bar_path))

        # ── Single anomaly explanation ────────────────────────────────
        if y_pred is not None:
            anomaly_idx = np.where(y_pred[idx] == 1)[0]
            if len(anomaly_idx) > 0:
                i = anomaly_idx[0]
                force_path = output_dir / "shap_single_anomaly.png"
                shap.force_plot(
                    self._explainer.expected_value
                    if hasattr(self._explainer, "expected_value")
                    else 0.0,
                    shap_values[i],
                    X_sample[i],
                    feature_names=self.feature_names,
                    matplotlib=True,
                    show=False,
                )
                plt.savefig(force_path, dpi=150, bbox_inches="tight")
                plt.close()
                mlflow.log_artifact(str(force_path))
                print(f"[SHAP] Single-sample force plot saved.")

        print(f"[SHAP] Plots logged to MLflow artifacts.")
        return summary_path

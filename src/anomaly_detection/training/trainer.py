"""
trainer.py — MLflow-integrated training loop.
Each model run is logged as a child run under the same parent experiment.
"""
from __future__ import annotations
import time
from pathlib import Path
import tempfile

import mlflow
import mlflow.sklearn
import numpy as np

from ..config import cfg
from ..models.base import BaseAnomalyModel
from ..evaluation.metrics import compute_metrics, print_report, plot_score_distributions, plot_comparison_bar


class Trainer:
    """
    Trains one or more anomaly detection models, logs everything to MLflow,
    and returns a summary dict.

    Usage:
        trainer = Trainer()
        results = trainer.run(models, X_train, X_test, y_train, y_test)
    """

    def __init__(self):
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
        mlflow.set_experiment(cfg.mlflow_experiment)

    def run(
        self,
        models: list[BaseAnomalyModel],
        X_train: np.ndarray,
        X_test:  np.ndarray,
        y_train: np.ndarray,
        y_test:  np.ndarray,
        run_name: str = "benchmark",
    ) -> dict:
        """
        Train all models, log to MLflow, return {model_name: (preds, scores)}.
        """
        results: dict     = {}
        metrics_by_model: dict = {}

        with mlflow.start_run(run_name=run_name) as parent_run:
            mlflow.log_params({
                "dataset":       cfg.dataset,
                "n_train":       len(X_train),
                "n_test":        len(X_test),
                "anomaly_rate":  float(y_test.mean()),
                "contamination": cfg.contamination,
            })

            for model in models:
                with mlflow.start_run(run_name=model.name, nested=True):
                    print(f"\n[Trainer] Fitting {model.name} ...")
                    t0 = time.time()

                    # Fit
                    if model.name == "autoencoder":
                        model.fit(X_train, y_train)
                    else:
                        model.fit(X_train)

                    fit_time = time.time() - t0

                    # Predict
                    preds  = model.predict(X_test)
                    scores = model.score_samples(X_test)

                    # Metrics
                    m = compute_metrics(y_test, preds, scores)
                    print_report(model.name, y_test, preds, scores)

                    # Log to MLflow
                    mlflow.log_params({**model.get_params(), "fit_time_s": round(fit_time, 2)})
                    mlflow.log_metrics(m)

                    # Log sklearn model if available
                    if hasattr(model, "sklearn_model"):
                        mlflow.sklearn.log_model(model.sklearn_model, artifact_path="model")

                    results[model.name]        = (preds, scores)
                    metrics_by_model[model.name] = m

            # Log comparison plots as artifacts on the parent run
            with tempfile.TemporaryDirectory() as tmp:
                dist_path = plot_score_distributions(results, y_test, Path(tmp) / "score_distributions.png")
                comp_path = plot_comparison_bar(metrics_by_model, Path(tmp) / "model_comparison.png")
                mlflow.log_artifact(str(dist_path))
                mlflow.log_artifact(str(comp_path))

            print(f"\n[Trainer] Run logged to MLflow: {parent_run.info.run_id}")

        return results

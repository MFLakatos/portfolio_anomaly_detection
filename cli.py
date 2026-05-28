#!/usr/bin/env python3
"""
cli.py — Command-line interface for the Anomaly Detection portfolio project.

Commands:
  train      Train one or all models and log to MLflow
  evaluate   Load a saved run and print metrics
  explain    Generate SHAP explanations for a trained model
  ui         Launch the MLflow UI in a browser
  info       Show current configuration

Usage:
  python cli.py train --model all --dataset kddcup99
  python cli.py train --model isolation_forest --dataset synthetic
  python cli.py explain --model isolation_forest
  python cli.py ui
  python cli.py info
"""
import sys
import os

# Ensure the src package is importable when running directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

console = Console()


# ── Helpers ───────────────────────────────────────────────────────────

def _build_models(model_name: str, contamination: float):
    from anomaly_detection.models import MODEL_REGISTRY
    if model_name == "all":
        return [cls(contamination=contamination) for cls in MODEL_REGISTRY.values()]
    if model_name not in MODEL_REGISTRY:
        console.print(f"[red]Unknown model '{model_name}'. "
                      f"Choose from: {', '.join(MODEL_REGISTRY)} or 'all'[/red]")
        sys.exit(1)
    return [MODEL_REGISTRY[model_name](contamination=contamination)]


def _load_data(dataset: str, test_size: float):
    from anomaly_detection.data import DataLoader, Preprocessor
    loader = DataLoader(dataset=dataset)
    X, y   = loader.load()
    pp     = Preprocessor(test_size=test_size)
    return pp.fit_split(X, y), X.shape[1]


# ── CLI entry point ───────────────────────────────────────────────────

@click.group()
def cli():
    """Anomaly Detection Portfolio — MLflow-tracked benchmark CLI."""
    pass


# ── train ─────────────────────────────────────────────────────────────

@cli.command()
@click.option("--model",        "-m", default="all",
              help="Model name or 'all'. Options: isolation_forest | extended_if | autoencoder | all")
@click.option("--dataset",      "-d", default=None,
              help="Dataset backend. Options: kddcup99 | csv | synthetic")
@click.option("--contamination","-c", default=None, type=float,
              help="Contamination ratio (default from .env)")
@click.option("--test-size",    "-t", default=0.3, type=float,
              help="Test split fraction (default: 0.3)")
@click.option("--run-name",     "-r", default="benchmark",
              help="MLflow parent run name")
@click.option("--explain",      "-e", is_flag=True, default=False,
              help="Also run SHAP after training (IF only, fast)")
def train(model, dataset, contamination, test_size, run_name, explain):
    """Train model(s) and log everything to MLflow."""
    from anomaly_detection.config import cfg
    from anomaly_detection.training.trainer import Trainer

    _contamination = contamination or cfg.contamination
    _dataset       = dataset or cfg.dataset

    console.print(Panel(
        f"[bold]Model:[/bold]         {model}\n"
        f"[bold]Dataset:[/bold]       {_dataset}\n"
        f"[bold]Contamination:[/bold] {_contamination}\n"
        f"[bold]Test size:[/bold]     {test_size}\n"
        f"[bold]MLflow URI:[/bold]    {cfg.mlflow_tracking_uri}",
        title="[cyan]Training Configuration[/cyan]",
        border_style="cyan",
    ))

    # Load data
    (X_train, X_test, y_train, y_test), n_features = _load_data(_dataset, test_size)

    # Build model(s)
    models = _build_models(model, _contamination)

    # Train
    trainer = Trainer()
    results = trainer.run(models, X_train, X_test, y_train, y_test, run_name=run_name)

    # SHAP (optional)
    if explain:
        _run_explain(models[0], X_train, X_test, results, n_features)

    console.print("\n[green bold]✓ Done.[/green bold] "
                  f"Open MLflow UI: [link={cfg.mlflow_tracking_uri}]{cfg.mlflow_tracking_uri}[/link]")


# ── explain ───────────────────────────────────────────────────────────

@cli.command()
@click.option("--model",        "-m", default="isolation_forest",
              help="Model to explain (default: isolation_forest, fastest with TreeExplainer)")
@click.option("--dataset",      "-d", default=None)
@click.option("--contamination","-c", default=None, type=float)
@click.option("--n-samples",    "-n", default=500, type=int,
              help="Number of test samples for SHAP (default: 500)")
def explain(model, dataset, contamination, n_samples):
    """Generate SHAP explanations and log plots to MLflow."""
    from anomaly_detection.config import cfg
    from anomaly_detection.explainability.shap_explainer import SHAPExplainer
    import tempfile, mlflow

    _contamination = contamination or cfg.contamination
    _dataset       = dataset or cfg.dataset

    console.print(f"[cyan]Running SHAP explain for '{model}' on '{_dataset}'...[/cyan]")

    (X_train, X_test, y_train, y_test), n_features = _load_data(_dataset, 0.3)
    models = _build_models(model, _contamination)
    m = models[0]

    if m.name == "autoencoder":
        m.fit(X_train, y_train)
    else:
        m.fit(X_train)

    preds = m.predict(X_test)
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment)

    with mlflow.start_run(run_name=f"explain_{m.name}"):
        with tempfile.TemporaryDirectory() as tmp:
            explainer = SHAPExplainer(m, X_train)
            explainer.explain(X_test, y_pred=preds, n_samples=n_samples, output_dir=tmp)

    console.print("[green bold]✓ SHAP plots logged to MLflow.[/green bold]")


# ── ui ────────────────────────────────────────────────────────────────

@cli.command()
def ui():
    """Open the MLflow tracking UI in your browser."""
    import webbrowser
    from anomaly_detection.config import cfg
    url = cfg.mlflow_tracking_uri
    console.print(f"[cyan]Opening MLflow UI at {url}[/cyan]")
    webbrowser.open(url)


# ── info ──────────────────────────────────────────────────────────────

@cli.command()
def info():
    """Show current configuration loaded from .env."""
    from anomaly_detection.config import cfg
    from anomaly_detection.models import MODEL_REGISTRY

    table = Table(title="Current Configuration", border_style="cyan")
    table.add_column("Key",   style="bold")
    table.add_column("Value", style="green")

    table.add_row("mlflow_tracking_uri",   cfg.mlflow_tracking_uri)
    table.add_row("mlflow_experiment",     cfg.mlflow_experiment)
    table.add_row("dataset",               cfg.dataset)
    table.add_row("contamination",         str(cfg.contamination))
    table.add_row("random_seed",           str(cfg.random_seed))
    table.add_row("data_dir",              cfg.data_dir)
    table.add_row("minio_endpoint",        cfg.minio_endpoint)
    table.add_row("minio_bucket",          cfg.minio_bucket)
    table.add_row("available_models",      ", ".join(MODEL_REGISTRY.keys()))

    console.print(table)


# ── private helpers ───────────────────────────────────────────────────

def _run_explain(model, X_train, X_test, results, n_features):
    from anomaly_detection.explainability.shap_explainer import SHAPExplainer
    from anomaly_detection.config import cfg
    import mlflow, tempfile

    preds = results[model.name][0]
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment)

    with mlflow.start_run(run_name=f"explain_{model.name}"):
        with tempfile.TemporaryDirectory() as tmp:
            explainer = SHAPExplainer(model, X_train)
            explainer.explain(X_test, y_pred=preds, output_dir=tmp)


if __name__ == "__main__":
    cli()

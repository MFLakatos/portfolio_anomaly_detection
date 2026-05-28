# Anomaly Detection Benchmark

> Unsupervised anomaly detection with **MLflow tracking**, **MinIO artifact storage**, and **SHAP explainability** — mirroring a production-grade ML pipeline.

**Author:** [Matías Fernández Lakatos](https://mflakatos.github.io/MFernandezLakatos.github.io/) · [LinkedIn](https://www.linkedin.com/in/mflakatos)

---

## What this project does

Benchmarks three unsupervised anomaly detection approaches on the [KDD Cup '99](https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html) network intrusion dataset (and optionally any CSV or synthetic data):

| Model | Approach | Notes |
|---|---|---|
| **Isolation Forest** | Tree ensemble, path-length scoring | Fast, scalable, sklearn |
| **Extended Isolation Forest** | Randomised hyperplane cuts | Eliminates IF's axis-alignment bias |
| **Autoencoder** | Deep reconstruction error | Learns latent normal representation |

All runs are tracked in **MLflow** with metrics, parameters, and comparison plots. **SHAP** explanations show *why* each sample was flagged.

## Architecture

```
cli.py                          ← orchestration entry point
src/anomaly_detection/
├── config.py                   ← .env-driven configuration
├── data/
│   ├── loader.py               ← pluggable: kddcup99 | csv | synthetic
│   └── preprocessor.py         ← StandardScaler + stratified split
├── models/
│   ├── base.py                 ← abstract interface (fit / predict / score_samples)
│   ├── isolation_forest.py
│   ├── extended_if.py
│   └── autoencoder.py          ← PyTorch
├── training/
│   └── trainer.py              ← MLflow parent+child runs, artifact logging
├── evaluation/
│   └── metrics.py              ← precision, recall, F1, ROC-AUC, plots
└── explainability/
    └── shap_explainer.py       ← TreeExplainer (IF) / KernelExplainer (generic)
```

## Quick Start

### 1. Clone and set up environment

```bash
git clone https://github.com/MFLakatos/portfolio_anomaly_detection
cd portfolio_anomaly_detection

python -m venv .venv && source .venv/bin/activate   # Linux/macOS
# or: .venv\Scripts\activate                         # Windows

pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env if you want to change MLflow/MinIO settings
```

### 3. Start infrastructure (MLflow + MinIO)

```bash
docker compose up -d
# MLflow UI  → http://localhost:5000
# MinIO UI   → http://localhost:9001  (login: minioadmin / minioadmin)
```

### 4. Run the benchmark

```bash
# Train all models on KDD Cup '99
python cli.py train --model all --dataset kddcup99

# Train only Isolation Forest on synthetic data
python cli.py train --model isolation_forest --dataset synthetic

# Train + SHAP explanations in one step
python cli.py train --model isolation_forest --explain

# SHAP only (after training)
python cli.py explain --model isolation_forest --n-samples 500

# Open MLflow UI
python cli.py ui

# Show current config
python cli.py info
```

### 5. Run tests

```bash
pytest tests/ -v
```

## CLI Reference

```
python cli.py train    [--model MODEL] [--dataset DATASET] [--contamination FLOAT]
                       [--test-size FLOAT] [--run-name STR] [--explain]

python cli.py explain  [--model MODEL] [--dataset DATASET] [--n-samples INT]

python cli.py ui       # opens MLflow tracking UI

python cli.py info     # prints current .env configuration
```

## MLflow Tracking

Every training run logs:
- **Parameters:** model hyperparameters, dataset, contamination, fit time
- **Metrics:** precision, recall, F1, ROC-AUC
- **Artifacts:** score distribution plots, model comparison bar chart, SHAP plots
- **Model:** sklearn model artifact (for IF)

Runs are grouped in a parent run with child runs per model — making it easy to compare experiments in the MLflow UI.

## Infrastructure (docker-compose)

| Service | URL | Purpose |
|---|---|---|
| MLflow | http://localhost:5000 | Experiment tracking UI |
| MinIO | http://localhost:9001 | S3-compatible artifact store |

This mirrors the **MinIO + MLflow** stack used in production at Gradiant.

## Connection to real work

This project is a public demonstration of the same core techniques used at [Gradiant](https://www.gradiant.org/) for early threat detection in corporate cybersecurity — applied here to a public benchmark dataset. The key differences in production are: live data streams via Kafka/Spark instead of a static CSV, and a much larger feature space derived from network telemetry.

---

*"Journey before destination"*

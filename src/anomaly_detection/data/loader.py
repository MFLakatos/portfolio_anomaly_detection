"""
loader.py — Pluggable dataset loader supporting three backends:
  - kddcup99   : KDD Cup '99 network intrusion (sklearn)
  - csv        : any CSV file (path from .env)
  - synthetic  : generated via sklearn.make_classification
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

from sklearn.datasets import fetch_kddcup99, make_classification
from sklearn.preprocessing import LabelEncoder

from ..config import cfg


class DataLoader:
    """
    Loads and returns (X, y) where y=1 means anomaly.

    Usage:
        loader = DataLoader(dataset="kddcup99")
        X, y   = loader.load()
    """

    def __init__(self, dataset: str | None = None):
        self.dataset = (dataset or cfg.dataset).lower()

    # ── Public ────────────────────────────────────────────────────────

    def load(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (X_scaled, y) — ready for model training."""
        if self.dataset == "kddcup99":
            return self._load_kddcup99()
        elif self.dataset == "csv":
            return self._load_csv()
        elif self.dataset == "synthetic":
            return self._load_synthetic()
        else:
            raise ValueError(
                f"Unknown dataset '{self.dataset}'. "
                "Choose from: kddcup99 | csv | synthetic"
            )

    # ── Backends ──────────────────────────────────────────────────────

    def _load_kddcup99(self) -> Tuple[np.ndarray, np.ndarray]:
        """KDD Cup '99 — 10% sample, binary label (normal=0, attack=1)."""
        raw = fetch_kddcup99(subset="10percent", as_frame=True, percent10=True)
        df  = raw.frame.copy()

        # Binary label
        df["is_anomaly"] = (df["labels"] != b"normal.").astype(int)

        # Encode categoricals
        for col in df.select_dtypes(include="object").columns:
            if col != "labels":
                df[col] = LabelEncoder().fit_transform(df[col].astype(str))

        feature_cols = [c for c in df.columns if c not in ("labels", "is_anomaly")]
        X = df[feature_cols].values.astype(np.float32)
        y = df["is_anomaly"].values

        print(f"[DataLoader] KDD Cup '99 — {len(X):,} samples, "
              f"anomaly rate: {y.mean():.1%}, features: {X.shape[1]}")
        return X, y

    def _load_csv(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generic CSV loader.
        Expected format: all numeric columns are features; last column is the label
        (0 = normal, 1 = anomaly).  Override CSV_PATH in .env.
        """
        path = Path(cfg.csv_path)
        if not path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {path}\n"
                "Set CSV_PATH in your .env file."
            )
        df = pd.read_csv(path)
        X  = df.iloc[:, :-1].values.astype(np.float32)
        y  = df.iloc[:,  -1].values.astype(int)
        print(f"[DataLoader] CSV '{path.name}' — {len(X):,} samples, features: {X.shape[1]}")
        return X, y

    def _load_synthetic(self, n_samples: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
        """Synthetic dataset — useful for unit tests and smoke-testing the pipeline."""
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=10,
            n_redundant=5,
            weights=[1 - cfg.contamination, cfg.contamination],
            random_state=cfg.random_seed,
        )
        print(f"[DataLoader] Synthetic — {len(X):,} samples, "
              f"anomaly rate: {y.mean():.1%}, features: {X.shape[1]}")
        return X.astype(np.float32), y

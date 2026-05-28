"""
preprocessor.py — Scaling, train/test split, and utilities.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..config import cfg


class Preprocessor:
    """
    Fits a StandardScaler on the training set and applies it to both splits.
    Also handles stratified train/test splitting.

    Usage:
        pp = Preprocessor()
        X_train, X_test, y_train, y_test = pp.fit_split(X, y)
        X_new_scaled = pp.transform(X_new)
    """

    def __init__(self, test_size: float = 0.3):
        self.test_size = test_size
        self.scaler = StandardScaler()
        self._fitted = False

    def fit_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split, fit scaler on train, return scaled arrays."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=cfg.random_seed,
            stratify=y,
        )
        X_train = self.scaler.fit_transform(X_train)
        X_test  = self.scaler.transform(X_test)
        self._fitted = True

        print(f"[Preprocessor] Train: {X_train.shape}  Test: {X_test.shape}  "
              f"Anomaly rate (test): {y_test.mean():.1%}")
        return X_train, X_test, y_train, y_test

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")
        return self.scaler.transform(X)

"""
base.py — Abstract interface that every anomaly model must implement.
This allows the trainer and CLI to be model-agnostic.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class BaseAnomalyModel(ABC):
    """
    Contract:
      fit(X_train)               → self
      predict(X)                 → np.ndarray of 0/1  (1 = anomaly)
      score_samples(X)           → np.ndarray of floats (higher = more anomalous)
      get_params()               → dict  (logged to MLflow)
    """

    name: str = "base"

    @abstractmethod
    def fit(self, X_train: np.ndarray) -> "BaseAnomalyModel":
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def get_params(self) -> dict:
        ...

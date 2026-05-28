from __future__ import annotations
import numpy as np
from sklearn.ensemble import IsolationForest

from .base import BaseAnomalyModel
from ..config import cfg


class IForestModel(BaseAnomalyModel):
    name = "isolation_forest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_features: float = 0.8,
        contamination: float | None = None,
    ):
        self.n_estimators  = n_estimators
        self.max_features  = max_features
        self.contamination = contamination or cfg.contamination
        self._model: IsolationForest | None = None

    def fit(self, X_train: np.ndarray) -> "IForestModel":
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            contamination=self.contamination,
            n_jobs=-1,
            random_state=cfg.random_seed,
        )
        self._model.fit(X_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # sklearn returns -1/+1; convert to 1/0
        return (self._model.predict(X) == -1).astype(int)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        # Negate: higher score → more anomalous
        return -self._model.decision_function(X)

    def get_params(self) -> dict:
        return {
            "model":         self.name,
            "n_estimators":  self.n_estimators,
            "max_features":  self.max_features,
            "contamination": self.contamination,
        }

    # Expose underlying model for SHAP TreeExplainer
    @property
    def sklearn_model(self) -> IsolationForest:
        return self._model

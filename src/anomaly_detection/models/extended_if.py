from __future__ import annotations
import numpy as np

from .base import BaseAnomalyModel
from ..config import cfg


class ExtendedIFModel(BaseAnomalyModel):
    """
    Extended Isolation Forest (EIF) — eliminates the hyperplane-alignment
    bias present in standard Isolation Forest.
    Requires: pip install eif
    """
    name = "extended_if"

    def __init__(
        self,
        n_trees: int = 200,
        sample_size: int = 256,
        extension_level: int = 1,
        contamination: float | None = None,
    ):
        self.n_trees         = n_trees
        self.sample_size     = sample_size
        self.extension_level = extension_level
        self.contamination   = contamination or cfg.contamination
        self._model          = None
        self._threshold      = None

    def fit(self, X_train: np.ndarray) -> "ExtendedIFModel":
        try:
            import eif
        except ImportError:
            raise ImportError(
                "Extended Isolation Forest requires the 'eif' package.\n"
                "Install it with: pip install eif"
            )
        self._model = eif.iForest(
            X_train,
            ntrees=self.n_trees,
            sample_size=self.sample_size,
            ExtensionLevel=self.extension_level,
        )
        # Compute threshold on training data
        train_scores     = self._model.compute_paths(X_in=X_train)
        self._threshold  = np.percentile(train_scores, (1 - self.contamination) * 100)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.score_samples(X)
        return (scores >= self._threshold).astype(int)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        return self._model.compute_paths(X_in=X)

    def get_params(self) -> dict:
        return {
            "model":           self.name,
            "n_trees":         self.n_trees,
            "sample_size":     self.sample_size,
            "extension_level": self.extension_level,
            "contamination":   self.contamination,
        }

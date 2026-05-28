from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset

from .base import BaseAnomalyModel
from ..config import cfg


class _AENet(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.1),
            nn.Linear(64, 32),        nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 64),         nn.ReLU(), nn.BatchNorm1d(64),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderModel(BaseAnomalyModel):
    """
    Autoencoder trained *only on normal samples*.
    Anomalies produce high reconstruction error → anomaly score.
    """
    name = "autoencoder"

    def __init__(
        self,
        latent_dim:    int   = 8,
        epochs:        int   = 30,
        batch_size:    int   = 512,
        lr:            float = 1e-3,
        contamination: float | None = None,
    ):
        self.latent_dim    = latent_dim
        self.epochs        = epochs
        self.batch_size    = batch_size
        self.lr            = lr
        self.contamination = contamination or cfg.contamination
        self._net: _AENet | None = None
        self._threshold: float | None = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train_losses: list[float] = []

    def fit(self, X_train: np.ndarray, y_train: np.ndarray | None = None) -> "AutoencoderModel":
        """
        If y_train is supplied, train only on normal samples (y=0).
        Otherwise trains on all of X_train.
        """
        X_normal = X_train[y_train == 0] if y_train is not None else X_train
        self._net = _AENet(input_dim=X_normal.shape[1], latent_dim=self.latent_dim).to(self._device)
        optimiser = optim.Adam(self._net.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        tensor = torch.FloatTensor(X_normal).to(self._device)
        loader = TorchDataLoader(TensorDataset(tensor, tensor), batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            self._net.train()
            epoch_loss = sum(
                self._step(xb, criterion, optimiser) for xb, _ in loader
            ) / len(loader)
            self.train_losses.append(epoch_loss)
            if (epoch + 1) % 10 == 0:
                print(f"  [AE] epoch {epoch+1:3d}/{self.epochs}  loss: {epoch_loss:.6f}")

        # Threshold = (1-contamination) percentile of train reconstruction error
        train_scores    = self._reconstruction_error(X_train)
        self._threshold = float(np.percentile(train_scores, (1 - self.contamination) * 100))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score_samples(X) >= self._threshold).astype(int)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        return self._reconstruction_error(X)

    def get_params(self) -> dict:
        return {
            "model":         self.name,
            "latent_dim":    self.latent_dim,
            "epochs":        self.epochs,
            "batch_size":    self.batch_size,
            "lr":            self.lr,
            "contamination": self.contamination,
            "device":        str(self._device),
        }

    # ── Private helpers ────────────────────────────────────────────────

    def _step(self, xb: torch.Tensor, criterion, optimiser) -> float:
        optimiser.zero_grad()
        loss = criterion(self._net(xb), xb)
        loss.backward()
        optimiser.step()
        return loss.item()

    def _reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        self._net.eval()
        with torch.no_grad():
            t = torch.FloatTensor(X).to(self._device)
            r = self._net(t).cpu().numpy()
        return np.mean((X - r) ** 2, axis=1)

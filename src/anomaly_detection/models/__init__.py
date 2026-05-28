from .isolation_forest import IForestModel
from .extended_if import ExtendedIFModel
from .autoencoder import AutoencoderModel
from .base import BaseAnomalyModel

MODEL_REGISTRY = {
    "isolation_forest": IForestModel,
    "extended_if":      ExtendedIFModel,
    "autoencoder":      AutoencoderModel,
}

__all__ = ["BaseAnomalyModel", "IForestModel", "ExtendedIFModel", "AutoencoderModel", "MODEL_REGISTRY"]

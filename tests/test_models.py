"""
tests/test_models.py — Smoke tests for all anomaly detection models.
Run with: pytest -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from anomaly_detection.data import DataLoader, Preprocessor
from anomaly_detection.models import IForestModel, AutoencoderModel, MODEL_REGISTRY


@pytest.fixture(scope="module")
def data():
    loader = DataLoader(dataset="synthetic")
    X, y   = loader.load()
    pp     = Preprocessor(test_size=0.3)
    X_train, X_test, y_train, y_test = pp.fit_split(X, y)
    return X_train, X_test, y_train, y_test


def test_isolation_forest_output_shape(data):
    X_train, X_test, y_train, y_test = data
    model = IForestModel()
    model.fit(X_train)
    preds  = model.predict(X_test)
    scores = model.score_samples(X_test)
    assert preds.shape  == y_test.shape
    assert scores.shape == y_test.shape
    assert set(np.unique(preds)).issubset({0, 1})


def test_isolation_forest_params(data):
    model = IForestModel(n_estimators=50)
    assert model.get_params()["n_estimators"] == 50


def test_autoencoder_output_shape(data):
    X_train, X_test, y_train, y_test = data
    model = AutoencoderModel(epochs=3, batch_size=128)  # fast for CI
    model.fit(X_train, y_train)
    preds  = model.predict(X_test)
    scores = model.score_samples(X_test)
    assert preds.shape  == y_test.shape
    assert scores.shape == y_test.shape
    assert set(np.unique(preds)).issubset({0, 1})


def test_model_registry_completeness():
    assert "isolation_forest" in MODEL_REGISTRY
    assert "extended_if"      in MODEL_REGISTRY
    assert "autoencoder"      in MODEL_REGISTRY


def test_data_loader_synthetic():
    loader = DataLoader(dataset="synthetic")
    X, y   = loader.load()
    assert X.ndim == 2
    assert y.ndim == 1
    assert len(X) == len(y)
    assert set(np.unique(y)).issubset({0, 1})

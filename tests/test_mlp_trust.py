import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models.mlp_trust import MLPTrust


def _make_separable_data(n=400, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(float)
    return X, y


def test_predict_proba_shape_and_range():
    X, y = _make_separable_data()
    model = MLPTrust(input_dim=5, hidden_dims=(8,), seed=0)
    probs = model.predict_proba(X)
    assert probs.shape == (len(X), 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all((probs >= 0) & (probs <= 1))


def test_training_reduces_loss():
    X, y = _make_separable_data(n=500, seed=1)
    model = MLPTrust(input_dim=5, hidden_dims=(16, 8), seed=1)
    model.set_scaler(X.mean(axis=0), X.std(axis=0))
    loss_before = model.loss(X, y)
    for _ in range(20):
        model.fit(X, y, epochs=1, lr=1e-2, batch_size=32)
    loss_after = model.loss(X, y)
    assert loss_after < loss_before


def test_training_achieves_reasonable_accuracy_on_separable_data():
    X, y = _make_separable_data(n=600, seed=2)
    model = MLPTrust(input_dim=5, hidden_dims=(16, 8), seed=2)
    model.set_scaler(X.mean(axis=0), X.std(axis=0))
    for _ in range(30):
        model.fit(X, y, epochs=1, lr=1e-2, batch_size=32)
    preds = model.predict(X)
    accuracy = np.mean(preds == y)
    assert accuracy > 0.85


def test_get_set_weights_roundtrip():
    model = MLPTrust(input_dim=4, hidden_dims=(6,), seed=0)
    weights = model.get_weights()
    model2 = MLPTrust(input_dim=4, hidden_dims=(6,), seed=99)  # different init
    model2.set_weights(weights)
    X = np.random.default_rng(0).normal(size=(10, 4))
    assert np.allclose(model.predict_proba(X), model2.predict_proba(X))


def test_num_parameters_matches_weight_sizes():
    model = MLPTrust(input_dim=10, hidden_dims=(8, 4), seed=0)
    total = sum(w.size for w in model.get_weights())
    assert model.num_parameters() == total

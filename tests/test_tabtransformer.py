import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models.tabtransformer import TabTransformer


def _make_data(n=40, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] - X[:, 1] > 0).astype(float)
    return X, y


def test_predict_proba_shape_and_range():
    X, y = _make_data()
    model = TabTransformer(input_dim=4, d_model=6, d_ff=12, seed=0)
    probs = model.predict_proba(X)
    assert probs.shape == (len(X), 2)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_num_parameters_under_edge_budget():
    model = TabTransformer(input_dim=30, d_model=32, d_ff=64, seed=0)
    assert model.num_parameters() < 50_000


def test_get_set_weights_roundtrip():
    model = TabTransformer(input_dim=5, d_model=6, d_ff=10, seed=0)
    weights = model.get_weights()
    model2 = TabTransformer(input_dim=5, d_model=6, d_ff=10, seed=99)
    model2.set_weights(weights)
    X = np.random.default_rng(0).normal(size=(8, 5))
    assert np.allclose(model.predict_proba(X), model2.predict_proba(X))


def test_training_reduces_loss():
    X, y = _make_data(n=200, d=4, seed=1)
    model = TabTransformer(input_dim=4, d_model=8, d_ff=16, seed=1)
    model.set_scaler(X.mean(axis=0), X.std(axis=0))
    loss_before = model.loss(X, y)
    for _ in range(15):
        model.fit(X, y, epochs=1, lr=5e-3, batch_size=32)
    loss_after = model.loss(X, y)
    assert loss_after < loss_before


def test_gradients_match_numerical_finite_difference():
    """The attention backward pass is hand-derived; verify every parameter
    group's analytic gradient against central-difference numerical
    gradients on a handful of entries, at float64 precision."""
    rng = np.random.default_rng(0)
    d, dm, df, n = 3, 4, 5, 6
    model = TabTransformer(input_dim=d, d_model=dm, d_ff=df, seed=0, l2=0.0)
    X = rng.normal(size=(n, d))
    y = rng.integers(0, 2, size=n).astype(float)

    probs, cache = model._forward(X)
    analytic = model._backward(y, cache)

    def loss_fn():
        p, _ = model._forward(X)
        eps = 1e-9
        return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))

    eps = 1e-5
    checked_any = False
    for name, grad in analytic.items():
        param = getattr(model, name)
        flat_param = param.reshape(-1)
        flat_grad = grad.reshape(-1)
        # Sample a few coordinates per parameter to keep this fast.
        n_check = min(4, flat_param.size)
        idxs = rng.choice(flat_param.size, size=n_check, replace=False)
        for idx in idxs:
            orig = flat_param[idx]
            flat_param[idx] = orig + eps
            loss_plus = loss_fn()
            flat_param[idx] = orig - eps
            loss_minus = loss_fn()
            flat_param[idx] = orig
            numeric_grad = (loss_plus - loss_minus) / (2 * eps)
            assert np.isclose(numeric_grad, flat_grad[idx], atol=1e-3, rtol=1e-2), (
                f"gradient mismatch for {name}[{idx}]: numeric={numeric_grad}, analytic={flat_grad[idx]}"
            )
            checked_any = True
    assert checked_any

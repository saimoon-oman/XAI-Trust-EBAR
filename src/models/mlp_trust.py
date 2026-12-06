"""From-scratch NumPy MLP trust classifier with an FL-compatible weight
interface (get_weights/set_weights return/accept a flat list of numpy
arrays, matching what src/fl/aggregators.py expects) and a
scikit-learn-style predict_proba for SHAP/LIME compatibility.

Binary classifier: label 1 = flagged/untrustworthy telemetry sample.
predict_proba[:, 1] is the attack probability; trust_score(X) = 1 - P(label=1)
is the on-chain trust score (high = trustworthy). Camera revision (R2-6):
the network output is a risk/attack probability; trust is defined explicitly
as one minus that probability so grounding happens on LOW trust.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def _relu(x):
    return np.maximum(0, x)


def _relu_grad(x):
    return (x > 0).astype(x.dtype)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class MLPTrust:
    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (64, 32),
                 seed: int = 0, l2: float = 1e-4):
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.l2 = l2
        self._rng = np.random.default_rng(seed)
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._init_weights()
        self._adam_state = None

    def _init_weights(self):
        dims = [self.input_dim] + self.hidden_dims + [1]
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = np.sqrt(2.0 / fan_in)
            self.W.append(self._rng.normal(0, scale, size=(fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))

    def set_scaler(self, mean: np.ndarray, std: np.ndarray):
        self._mean = mean
        self._std = np.where(std < 1e-8, 1.0, std)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self._mean is None:
            return X
        return (X - self._mean) / self._std

    # ---- FL weight interface -------------------------------------------------
    def get_weights(self) -> List[np.ndarray]:
        out = []
        for w, b in zip(self.W, self.b):
            out.append(w.copy())
            out.append(b.copy())
        return out

    def set_weights(self, weights: List[np.ndarray]):
        n_layers = len(self.W)
        assert len(weights) == 2 * n_layers
        for i in range(n_layers):
            self.W[i] = weights[2 * i].copy()
            self.b[i] = weights[2 * i + 1].copy()

    def num_parameters(self) -> int:
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)

    # ---- forward / backward ---------------------------------------------------
    def _forward(self, X: np.ndarray):
        activations = [X]
        pre_acts = []
        a = X
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]
            pre_acts.append(z)
            a = _relu(z)
            activations.append(a)
        z_out = a @ self.W[-1] + self.b[-1]
        pre_acts.append(z_out)
        probs = _sigmoid(z_out).ravel()
        return probs, activations, pre_acts

    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        # Chunked inference for symmetry with TabTransformer (camera fix);
        # keeps large test-set evals bounded in memory.
        X = self._scale(np.asarray(X, dtype=float))
        parts = []
        for start in range(0, len(X), batch_size):
            parts.append(self._forward(X[start:start + batch_size])[0])
        p1 = np.concatenate(parts)
        return np.stack([1 - p1, p1], axis=1)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def trust_score(self, X: np.ndarray) -> np.ndarray:
        """On-chain trust score: 1 - P(label=1). High = trustworthy.

        Grounding/alerting acts on LOW trust (e.g. trust 0.09 <=> attack
        probability 0.91). See R2-6 camera revision.
        """
        return 1.0 - self.predict_proba(X)[:, 1]

    def _backward(self, X, y, probs, activations, pre_acts):
        n = X.shape[0]
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)

        dz = (probs - y).reshape(-1, 1) / n  # BCE + sigmoid grad
        for i in reversed(range(len(self.W))):
            a_prev = activations[i]
            grads_W[i] = a_prev.T @ dz + self.l2 * self.W[i]
            grads_b[i] = dz.sum(axis=0)
            if i > 0:
                da_prev = dz @ self.W[i].T
                dz = da_prev * _relu_grad(pre_acts[i - 1])
        return grads_W, grads_b

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        X = self._scale(np.asarray(X, dtype=float))
        probs = self._forward(X)[0]
        eps = 1e-9
        bce = -np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))
        return float(bce)

    def _init_adam(self):
        self._adam_state = {
            "m_W": [np.zeros_like(w) for w in self.W], "v_W": [np.zeros_like(w) for w in self.W],
            "m_b": [np.zeros_like(b) for b in self.b], "v_b": [np.zeros_like(b) for b in self.b],
            "t": 0,
        }

    def _adam_step(self, grads_W, grads_b, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        if self._adam_state is None:
            self._init_adam()
        s = self._adam_state
        s["t"] += 1
        t = s["t"]
        for i in range(len(self.W)):
            s["m_W"][i] = beta1 * s["m_W"][i] + (1 - beta1) * grads_W[i]
            s["v_W"][i] = beta2 * s["v_W"][i] + (1 - beta2) * (grads_W[i] ** 2)
            m_hat = s["m_W"][i] / (1 - beta1 ** t)
            v_hat = s["v_W"][i] / (1 - beta2 ** t)
            self.W[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            s["m_b"][i] = beta1 * s["m_b"][i] + (1 - beta1) * grads_b[i]
            s["v_b"][i] = beta2 * s["v_b"][i] + (1 - beta2) * (grads_b[i] ** 2)
            m_hat_b = s["m_b"][i] / (1 - beta1 ** t)
            v_hat_b = s["v_b"][i] / (1 - beta2 ** t)
            self.b[i] -= lr * m_hat_b / (np.sqrt(v_hat_b) + eps)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 1, lr: float = 1e-3,
            batch_size: int = 32, rng: Optional[np.random.Generator] = None) -> float:
        """Local training (used both for centralized baselines and per-round FL
        client updates). Returns the final-epoch mean training loss."""
        rng = rng or self._rng
        X = self._scale(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        n = X.shape[0]
        final_loss = 0.0
        for _ in range(epochs):
            order = rng.permutation(n)
            losses = []
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb, yb = X[idx], y[idx]
                probs, activations, pre_acts = self._forward(xb)
                grads_W, grads_b = self._backward(xb, yb, probs, activations, pre_acts)
                self._adam_step(grads_W, grads_b, lr)
                eps = 1e-9
                losses.append(-np.mean(yb * np.log(probs + eps) + (1 - yb) * np.log(1 - probs + eps)))
            final_loss = float(np.mean(losses))
        return final_loss

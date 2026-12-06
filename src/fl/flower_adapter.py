"""Real Flower + PyTorch FL track (guideline Section 5.3).

Implements the trust classifier as a PyTorch nn.Module and wires it into
flwr.simulation with built-in FedAvg plus custom Strategy subclasses for
Krum and Trimmed-mean (reusing src/fl/aggregators.py's implementations, so
both tracks share the exact same aggregation math).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import flwr as fl
from flwr.common import FitRes, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from fl.aggregators import krum as krum_aggregate
from fl.aggregators import trimmed_mean as trimmed_mean_aggregate


class TorchMLP(nn.Module):
    """Mirrors models.mlp_trust.MLPTrust's architecture exactly (same layer
    shapes/order) so weights can be transplanted 1:1 between the two for the
    parity check."""

    def __init__(self, input_dim: int, hidden_dims=(64, 32)):
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return torch.sigmoid(self.layers[-1](x)).squeeze(-1)

    def get_numpy_weights(self) -> List[np.ndarray]:
        out = []
        for layer in self.layers:
            out.append(layer.weight.detach().cpu().numpy().T.copy())  # (in,out) to match MLPTrust
            out.append(layer.bias.detach().cpu().numpy().copy())
        return out

    def set_numpy_weights(self, weights: List[np.ndarray]):
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                w, b = weights[2 * i], weights[2 * i + 1]
                layer.weight.copy_(torch.tensor(w.T.copy(), dtype=layer.weight.dtype))
                layer.bias.copy_(torch.tensor(b.copy(), dtype=layer.bias.dtype))


def _minibatch_local_train(model: TorchMLP, X: np.ndarray, y: np.ndarray, epochs: int, lr: float,
                            batch_size: int, rng: np.random.Generator, dtype=torch.float64):
    """Standard mini-batch Adam training, fresh optimizer state each call
    (matching FLClient.local_train's per-round reset — see log.md's Bugs
    Found and Fixed) — used for the Section 5.3 Step 2 headline-confirmation
    runs, where reproducing the NumPy sweep's actual training regime matters
    more than the full-batch determinism the parity check needed."""
    model = model.to(dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    loss_fn = nn.BCELoss()
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            X_t = torch.tensor(X[idx], dtype=dtype)
            y_t = torch.tensor(y[idx], dtype=dtype)
            optimizer.zero_grad()
            preds = model(X_t)
            loss = loss_fn(preds, y_t)
            loss.backward()
            optimizer.step()
    return model


def _full_batch_local_train(model: TorchMLP, X: np.ndarray, y: np.ndarray, epochs: int, lr: float,
                             dtype=torch.float64):
    """Deterministic full-batch Adam training (no mini-batch shuffling) so
    the parity check has no batch-order randomness to reconcile between the
    NumPy and PyTorch implementations."""
    model = model.to(dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    loss_fn = nn.BCELoss()
    X_t = torch.tensor(X, dtype=dtype)
    y_t = torch.tensor(y, dtype=dtype)
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(X_t)
        loss = loss_fn(preds, y_t)
        loss.backward()
        optimizer.step()
    return model


class TorchFlowerClient(fl.client.NumPyClient):
    def __init__(self, input_dim: int, hidden_dims, X: np.ndarray, y: np.ndarray,
                 local_epochs: int, lr: float, is_byzantine: bool = False,
                 attack_type: str = "none", model_poison_mode: str = "scale",
                 poison_scale: float = -8.0, seed: int = 0, batch_size: int = 32):
        """attack_type: one of 'none', 'label_flip', 'model_poison' — mirrors
        fl.client.FLClient so the real-Flower track can reproduce the same
        Byzantine conditions as the NumPy sweep (Section 5.3 Step 2)."""
        self.model = TorchMLP(input_dim, hidden_dims).to(torch.float64)
        self.X = X
        self.y = y
        self.local_epochs = local_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.is_byzantine = is_byzantine
        self.attack_type = attack_type if is_byzantine else "none"
        self.model_poison_mode = model_poison_mode
        self.poison_scale = poison_scale
        self.rng = np.random.default_rng(seed)

    def get_parameters(self, config):
        return self.model.get_numpy_weights()

    def fit(self, parameters, config):
        global_weights = [w.copy() for w in parameters]
        self.model.set_numpy_weights(global_weights)

        y_train = 1 - self.y if self.attack_type == "label_flip" else self.y
        _minibatch_local_train(self.model, self.X, y_train, self.local_epochs, self.lr,
                                self.batch_size, self.rng)
        local_weights = self.model.get_numpy_weights()

        if self.attack_type == "model_poison":
            local_weights = self._poison(global_weights, local_weights)
            self.model.set_numpy_weights(local_weights)

        return local_weights, len(self.y), {}

    def _poison(self, global_weights, local_weights):
        if self.model_poison_mode == "scale":
            return [g + self.poison_scale * (l - g) for g, l in zip(global_weights, local_weights)]
        elif self.model_poison_mode == "random":
            return [self.rng.normal(0, np.std(w) * 5 + 1e-3, size=w.shape) for w in local_weights]
        else:
            raise ValueError(f"unknown model_poison_mode: {self.model_poison_mode}")

    def evaluate(self, parameters, config):
        self.model.set_numpy_weights(parameters)
        X_t = torch.tensor(self.X, dtype=torch.float64)
        y_t = torch.tensor(self.y, dtype=torch.float64)
        with torch.no_grad():
            preds = self.model(X_t)
            loss = nn.BCELoss()(preds, y_t).item()
        return loss, len(self.y), {}


def _aggregate_fit_results(results: List[tuple], byzantine_aggregate_fn) -> Parameters:
    weight_sets = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
    aggregated = byzantine_aggregate_fn(weight_sets)
    return ndarrays_to_parameters(aggregated)


class KrumStrategy(FedAvg):
    def __init__(self, num_byzantine: int, **kwargs):
        super().__init__(**kwargs)
        self.num_byzantine = num_byzantine

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        params = _aggregate_fit_results(results, lambda ws: krum_aggregate(ws, self.num_byzantine))
        return params, {}


class TrimmedMeanStrategy(FedAvg):
    def __init__(self, trim_ratio: float, **kwargs):
        super().__init__(**kwargs)
        self.trim_ratio = trim_ratio

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        params = _aggregate_fit_results(results, lambda ws: trimmed_mean_aggregate(ws, self.trim_ratio))
        return params, {}


def make_client_fn(client_datasets: List[tuple], input_dim: int, hidden_dims, local_epochs: int, lr: float,
                    batch_size: int = 32, byzantine_config: Optional[List[dict]] = None):
    """byzantine_config[i], if given, may set is_byzantine/attack_type/
    model_poison_mode/poison_scale for client i (Section 5.3 Step 2)."""
    def client_fn(cid: str):
        idx = int(cid)
        X, y = client_datasets[idx]
        cfg = (byzantine_config[idx] if byzantine_config else {})
        return TorchFlowerClient(input_dim, hidden_dims, X, y, local_epochs, lr,
                                  batch_size=batch_size, seed=idx, **cfg).to_client()
    return client_fn

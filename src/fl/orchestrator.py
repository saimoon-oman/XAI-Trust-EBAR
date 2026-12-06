"""Custom FL orchestrator (guideline Section 5): drives multi-round
federated training across a cohort of (possibly Byzantine) clients using
a pluggable aggregator (FedAvg / Krum / Trimmed-mean).

This is the fast NumPy-scaffold orchestrator used for the full
Byzantine-ratio x aggregator x cohort-size sweep (Section 5.2); the real
Flower/PyTorch track (Section 5.3, src/fl/flower_adapter.py) confirms
headline configurations separately.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from fl.aggregators import fedavg, krum, trimmed_mean
from fl.client import FLClient
from models.mlp_trust import MLPTrust


class FLOrchestrator:
    def __init__(self, clients: List[FLClient], input_dim: int, hidden_dims=(64, 32),
                 aggregator: str = "fedavg", num_byzantine: Optional[int] = None,
                 trim_ratio: float = 0.2, seed: int = 0):
        if aggregator not in ("fedavg", "krum", "trimmed_mean"):
            raise ValueError(f"unknown aggregator: {aggregator}")
        self.clients = clients
        self.aggregator = aggregator
        self.num_byzantine = num_byzantine if num_byzantine is not None else sum(c.is_byzantine for c in clients)
        self.trim_ratio = trim_ratio
        self.global_model = MLPTrust(input_dim=input_dim, hidden_dims=hidden_dims, seed=seed)

        all_X = np.concatenate([c.X for c in clients], axis=0)
        self.scaler_mean = all_X.mean(axis=0)
        self.scaler_std = all_X.std(axis=0)
        self.global_model.set_scaler(self.scaler_mean, self.scaler_std)

    def _aggregate(self, client_weights, client_sizes):
        if self.aggregator == "fedavg":
            return fedavg(client_weights, client_sizes)
        elif self.aggregator == "krum":
            return krum(client_weights, num_byzantine=self.num_byzantine)
        elif self.aggregator == "trimmed_mean":
            return trimmed_mean(client_weights, trim_ratio=self.trim_ratio)

    def run(self, rounds: int, local_epochs: int = 1, lr: float = 1e-3,
            batch_size: int = 32, eval_fn=None) -> dict:
        """Runs `rounds` of FL. If eval_fn is given (callable(model) -> dict of
        metrics), evaluates the global model after every round and returns a
        history dict; otherwise only the final round's metrics (if any)."""
        history = {"round": [], "metrics": []}
        global_weights = self.global_model.get_weights()

        for rnd in range(rounds):
            client_weights = []
            client_sizes = []
            for client in self.clients:
                w = client.local_train(global_weights, scaler_mean=self.scaler_mean,
                                        scaler_std=self.scaler_std, epochs=local_epochs,
                                        lr=lr, batch_size=batch_size)
                client_weights.append(w)
                client_sizes.append(client.num_samples)

            global_weights = self._aggregate(client_weights, client_sizes)
            self.global_model.set_weights(global_weights)

            if eval_fn is not None:
                metrics = eval_fn(self.global_model)
                history["round"].append(rnd)
                history["metrics"].append(metrics)

        return history

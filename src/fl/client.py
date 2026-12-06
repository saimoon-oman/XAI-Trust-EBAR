"""Byzantine-capable FL client (guideline Section 5.1 / 5.2.3).

Two attack families, applied by a configurable subset of clients:
  - label_flip: local labels are flipped (0<->1) before local training,
    so the client trains toward the wrong decision boundary.
  - model_poison: after honest local training, the resulting weight
    update is corrupted before being sent to the server, either by
    gradient-scaling (amplifying the update in the wrong direction) or
    substituting random weights.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from models.mlp_trust import MLPTrust

WeightSet = List[np.ndarray]


class FLClient:
    def __init__(self, client_id: int, X: np.ndarray, y: np.ndarray,
                 input_dim: int, hidden_dims=(64, 32), is_byzantine: bool = False,
                 attack_type: str = "none", model_poison_mode: str = "scale",
                 poison_scale: float = -8.0, seed: int = 0):
        """attack_type: one of 'none', 'label_flip', 'model_poison'."""
        if attack_type not in ("none", "label_flip", "model_poison"):
            raise ValueError(f"unknown attack_type: {attack_type}")
        self.client_id = client_id
        self.X = X
        self.y = y
        self.is_byzantine = is_byzantine
        self.attack_type = attack_type if is_byzantine else "none"
        self.model_poison_mode = model_poison_mode
        self.poison_scale = poison_scale
        self.rng = np.random.default_rng(seed * 100003 + client_id)
        self.model = MLPTrust(input_dim=input_dim, hidden_dims=hidden_dims, seed=seed * 100003 + client_id)

    @property
    def num_samples(self) -> int:
        return len(self.y)

    def _training_labels(self) -> np.ndarray:
        if self.attack_type == "label_flip":
            return 1 - self.y
        return self.y

    def local_train(self, global_weights: WeightSet, scaler_mean: Optional[np.ndarray] = None,
                     scaler_std: Optional[np.ndarray] = None, epochs: int = 1,
                     lr: float = 1e-3, batch_size: int = 32) -> WeightSet:
        if scaler_mean is not None:
            self.model.set_scaler(scaler_mean, scaler_std)
        self.model.set_weights([w.copy() for w in global_weights])
        # Standard FedAvg assumes stateless clients: local optimizer state must
        # not carry Adam momentum/variance across communication rounds from a
        # previous (now-discarded) set of global weights.
        self.model._adam_state = None

        y_train = self._training_labels()
        self.model.fit(self.X, y_train, epochs=epochs, lr=lr, batch_size=batch_size, rng=self.rng)
        local_weights = self.model.get_weights()

        if self.attack_type == "model_poison":
            local_weights = self._poison(global_weights, local_weights)

        return local_weights

    def _poison(self, global_weights: WeightSet, local_weights: WeightSet) -> WeightSet:
        if self.model_poison_mode == "scale":
            # Gradient-scaling attack: amplify (and typically invert) the
            # honest update direction so the aggregated result is pulled
            # far off course.
            poisoned = []
            for g, l in zip(global_weights, local_weights):
                delta = l - g
                poisoned.append(g + self.poison_scale * delta)
            return poisoned
        elif self.model_poison_mode == "random":
            return [self.rng.normal(0, np.std(w) * 5 + 1e-3, size=w.shape) for w in local_weights]
        else:
            raise ValueError(f"unknown model_poison_mode: {self.model_poison_mode}")

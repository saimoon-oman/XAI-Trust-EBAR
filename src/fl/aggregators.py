"""Byzantine-(non-)robust FL aggregators: FedAvg, Krum, Trimmed-mean.

Reference algorithms (guideline Section 5.1):
  - FedAvg: McMahan et al., 2017, "Communication-Efficient Learning of
    Deep Networks from Decentralized Data"
  - Krum: Blanchard et al., 2017, "Machine Learning with Adversaries:
    Byzantine Tolerant Gradient Descent"
  - Trimmed-mean: Yin et al., 2018, "Byzantine-Robust Distributed Learning:
    Towards Optimal Statistical Rates"

A "weight set" is a list of numpy arrays (one per model parameter tensor),
matching the layer shapes returned by a model's `get_weights()`.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

WeightSet = List[np.ndarray]


def _flatten(weights: WeightSet) -> np.ndarray:
    return np.concatenate([w.ravel() for w in weights])


def _unflatten(flat: np.ndarray, template: WeightSet) -> WeightSet:
    out = []
    i = 0
    for w in template:
        n = w.size
        out.append(flat[i:i + n].reshape(w.shape))
        i += n
    return out


def fedavg(client_weights: Sequence[WeightSet], client_sizes: Sequence[int]) -> WeightSet:
    """Sample-size-weighted average, per McMahan et al. 2017."""
    if len(client_weights) == 0:
        raise ValueError("fedavg requires at least one client")
    sizes = np.asarray(client_sizes, dtype=float)
    weights_norm = sizes / sizes.sum()
    template = client_weights[0]
    agg = [np.zeros_like(w) for w in template]
    for cw, wnorm in zip(client_weights, weights_norm):
        for i, layer in enumerate(cw):
            agg[i] += wnorm * layer
    return agg


def krum(client_weights: Sequence[WeightSet], num_byzantine: int, multi_k: int = 1) -> WeightSet:
    """Krum (or Multi-Krum if multi_k > 1), per Blanchard et al. 2017.

    Selects the client update(s) whose sum of squared distances to its
    n - f - 2 nearest neighbors is smallest, discarding the influence of
    up to `num_byzantine` (f) adversarial clients without ever averaging
    across all clients (which a single poisoned update could otherwise
    dominate).
    """
    n = len(client_weights)
    f = num_byzantine
    if n - f - 2 < 1:
        raise ValueError(
            f"Krum requires n - f - 2 >= 1 (n={n}, f={f}); cohort too small/too many Byzantine clients"
        )
    flat = np.stack([_flatten(w) for w in client_weights])  # (n, d)
    sq_dists = np.sum((flat[:, None, :] - flat[None, :, :]) ** 2, axis=-1)  # (n, n)
    np.fill_diagonal(sq_dists, np.inf)

    k = n - f - 2
    scores = np.zeros(n)
    for i in range(n):
        nearest = np.sort(sq_dists[i])[:k]
        scores[i] = nearest.sum()

    selected = np.argsort(scores)[:multi_k]
    if multi_k == 1:
        return client_weights[selected[0]]
    # Multi-Krum: average the selected clients' updates.
    avg_flat = flat[selected].mean(axis=0)
    return _unflatten(avg_flat, client_weights[0])


def trimmed_mean(client_weights: Sequence[WeightSet], trim_ratio: float) -> WeightSet:
    """Coordinate-wise trimmed mean, per Yin et al. 2018.

    For each parameter coordinate, discard the top and bottom
    `trim_ratio` fraction of client values, then average the rest.
    """
    n = len(client_weights)
    if not 0 <= trim_ratio < 0.5:
        raise ValueError("trim_ratio must be in [0, 0.5)")
    trim_k = int(np.floor(trim_ratio * n))

    flat = np.stack([_flatten(w) for w in client_weights])  # (n, d)
    sorted_flat = np.sort(flat, axis=0)
    if trim_k > 0:
        kept = sorted_flat[trim_k:n - trim_k]
    else:
        kept = sorted_flat
    avg_flat = kept.mean(axis=0)
    return _unflatten(avg_flat, client_weights[0])


AGGREGATORS = {
    "fedavg": fedavg,
    "krum": krum,
    "trimmed_mean": trimmed_mean,
}

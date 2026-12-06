"""Lightweight, dependency-free permutation-SHAP-style explainability
module (guideline Section 4), fast enough to run after every FL
aggregation round. Validated for fidelity against real SHAP separately
in src/xai/real_shap_lime.py's fidelity-check routine.

Two outputs, both required by the proposal's evaluation table (Section 7):
  - global_importance: fleet-wide feature importance via permutation
    (mirrors sklearn's permutation_importance but scored on prediction
    shift, so it needs no ground-truth labels and is cheap per round).
  - local_shap_values: an approximate per-instance Shapley attribution
    via random-order feature introduction (the same Monte-Carlo estimator
    real SHAP's PermutationExplainer is built on, implemented from scratch
    here for speed).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def global_importance(predict_fn: Callable[[np.ndarray], np.ndarray], X: np.ndarray,
                       n_repeats: int = 5, seed: int = 0) -> np.ndarray:
    """Permutation feature importance scored on mean absolute shift in the
    predicted positive-class probability. `predict_fn(X) -> prob of class 1`.
    Returns an array of shape (n_features,)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    baseline = predict_fn(X)

    importance = np.zeros(d)
    for j in range(d):
        shifts = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            perturbed = predict_fn(X_perm)
            shifts.append(np.mean(np.abs(perturbed - baseline)))
        importance[j] = np.mean(shifts)
    return importance


def _local_shap_deterministic(predict_fn, x, background, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic variant for replayable audit records (v2, P04.2).

    Same permutation-sampling estimator, but: the caller passes an explicit Generator (seeded by the EBAR
    seed rule); for each of the M samples the background row and the feature order are drawn from it in a
    fixed sequence; the d+1 coalition rows of one permutation are evaluated in one float64 batch.
    """
    x = np.asarray(x, dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    d, n_bg = x.shape[0], background.shape[0]
    contributions = np.zeros(d, dtype=np.float64)
    for _ in range(n_samples):
        bg_row = background[int(rng.integers(n_bg))]
        order = rng.permutation(d)
        rows = np.tile(bg_row, (d + 1, 1))
        for k, j in enumerate(order):
            rows[k + 1:, j] = x[j]
        preds = np.asarray(predict_fn(rows), dtype=np.float64)
        contributions[order] += np.diff(preds)
    return contributions / n_samples


def local_shap_values(predict_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                       background: np.ndarray, n_samples: int = 100,
                       seed: int = 0, mode: str = "legacy",
                       rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Approximate per-feature Shapley values for a single instance `x`
    (shape (d,)) via the standard permutation-sampling Shapley estimator:
    for random orderings of features, add `x`'s features one at a time
    into a background-drawn baseline row and attribute the resulting
    prediction change to the feature just added. Averaged over many
    orderings and background draws, this converges to the exact Shapley
    values (same estimator real SHAP's PermutationExplainer uses).

    mode="legacy" (default) is the v1 behaviour, unchanged. mode="deterministic" requires an explicit
    ``rng`` (numpy Generator) and uses ``n_samples`` as the fixed M (see _local_shap_deterministic).
    """
    if mode == "deterministic":
        if rng is None:
            raise ValueError("mode='deterministic' requires an explicit numpy Generator (rng)")
        return _local_shap_deterministic(predict_fn, x, background, n_samples, rng)
    if mode != "legacy":
        raise ValueError(f"unknown mode {mode!r}")
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    d = x.shape[0]
    background = np.asarray(background, dtype=float)
    n_bg = background.shape[0]

    contributions = np.zeros(d)
    for _ in range(n_samples):
        bg_row = background[rng.integers(n_bg)].copy()
        order = rng.permutation(d)
        current = bg_row.copy()
        prev_pred = predict_fn(current[None, :])[0]
        for feat_idx in order:
            current[feat_idx] = x[feat_idx]
            new_pred = predict_fn(current[None, :])[0]
            contributions[feat_idx] += new_pred - prev_pred
            prev_pred = new_pred

    return contributions / n_samples


def topk_overlap(importance_a: np.ndarray, importance_b: np.ndarray, k: int) -> float:
    """Fraction overlap between the top-k feature indices of two importance
    vectors — the cross-client consistency metric (guideline Section 4)."""
    top_a = set(np.argsort(importance_a)[::-1][:k].tolist())
    top_b = set(np.argsort(importance_b)[::-1][:k].tolist())
    return len(top_a & top_b) / k


def pairwise_topk_consistency(client_importances: list[np.ndarray], k: int) -> float:
    """Mean pairwise top-k overlap across all client (depot) importance
    vectors — a single fleet-wide consistency score."""
    n = len(client_importances)
    if n < 2:
        return 1.0
    scores = []
    for i in range(n):
        for j in range(i + 1, n):
            scores.append(topk_overlap(client_importances[i], client_importances[j], k))
    return float(np.mean(scores))

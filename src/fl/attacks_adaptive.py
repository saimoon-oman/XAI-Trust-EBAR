"""Adaptive Byzantine attacks (P07.2) on flat client updates.

Threat model: an **omniscient** adversary. The Byzantine clients see every benign update of the round
(``B``, shape (h, d)) and know n and f; this is the standard worst case used by Baruch et al. 2019 and
Shejwalkar & Houmansadr 2021. All Byzantine clients send the same malicious vector.

  alie      Baruch et al. 2019: u = mu - z * sigma, s = floor(n/2 + 1) - f, z = Phi^-1((n - s) / n)
  ipm       Xie et al. 2020 (inner-product manipulation): u = -eps * mu, eps in {0.1, 10}
  minmax    Shejwalkar & Houmansadr 2021: u = mu + gamma * p with p = -sigma (the paper's default
            "std" perturbation); gamma = largest value with max_i ||u - b_i|| <= max_{i,j} ||b_i - b_j||
  minsum    as minmax but sum_i ||u - b_i||^2 <= max_i sum_j ||b_i - b_j||^2
  gamma is found by the paper's binary search (initial 50, step halved until the change < 1e-5).
Label-flip and scale (lambda = -8) need local training, so they live in the FL engine (fl.fl_v2).
mu, sigma are the coordinate-wise mean and population std of the benign updates.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

GAMMA_INIT = 50.0
GAMMA_TOL = 1e-5


def _stats(B):
    B = np.asarray(B, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] < 1:
        raise ValueError("benign updates must be a non-empty (h, d) array")
    return B, B.mean(axis=0), B.std(axis=0)


def alie_z(n: int, f: int) -> float:
    s = int(np.floor(n / 2 + 1)) - f
    if s <= 0:  # the attacker alone is a majority: the paper's bound is undefined; use z for s = 1
        s = 1
    return NormalDist().inv_cdf((n - s) / n)


def alie(B, n: int, f: int) -> np.ndarray:
    B, mu, sd = _stats(B)
    return mu - alie_z(n, f) * sd


def ipm(B, eps: float) -> np.ndarray:
    B, mu, _ = _stats(B)
    return -eps * mu


def _binary_search(ok) -> float:
    """Shejwalkar & Houmansadr's search: largest gamma with ok(gamma), starting from GAMMA_INIT."""
    gamma, step, succ = GAMMA_INIT, GAMMA_INIT, 0.0
    while abs(succ - gamma) > GAMMA_TOL:
        if ok(gamma):
            succ = gamma
            gamma = gamma + step / 2
        else:
            gamma = gamma - step / 2
        step /= 2
    return succ


def _pair_sq(B: np.ndarray) -> np.ndarray:
    g = B @ B.T
    nrm = np.diag(g)
    return np.maximum(nrm[:, None] + nrm[None, :] - 2 * g, 0.0)


def minmax(B, return_gamma: bool = False):
    B, mu, sd = _stats(B)
    p = -sd
    bound = np.sqrt(_pair_sq(B).max())

    def ok(g):
        return np.sqrt(((B - (mu + g * p)) ** 2).sum(axis=1)).max() <= bound
    g = _binary_search(ok)
    u = mu + g * p
    return (u, g) if return_gamma else u


def minsum(B, return_gamma: bool = False):
    B, mu, sd = _stats(B)
    p = -sd
    bound = _pair_sq(B).sum(axis=1).max()

    def ok(g):
        return ((B - (mu + g * p)) ** 2).sum() <= bound
    g = _binary_search(ok)
    u = mu + g * p
    return (u, g) if return_gamma else u


OMNISCIENT = ("alie", "ipm_0.1", "ipm_10", "minmax", "minsum")
TRAINING = ("label_flip", "scale")
ALL = TRAINING + OMNISCIENT


def malicious(kind: str, B, n: int, f: int) -> np.ndarray:
    if kind == "alie":
        return alie(B, n, f)
    if kind.startswith("ipm_"):
        return ipm(B, float(kind.split("_", 1)[1]))
    if kind == "minmax":
        return minmax(B)
    if kind == "minsum":
        return minsum(B)
    raise ValueError(f"not an omniscient update attack: {kind}")

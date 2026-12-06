"""Server-side Gaussian mechanism over clipped client updates (P10.1; minimal version written in P07 so the
E9 grid can be smoke-tested and the clip norm fixed in the pre-registration).

Order: clip every update to L2 norm C -> (robust) aggregate -> add N(0, (sigma * Delta)^2 I).
Adjacency: replace one client's update (client-level DP for a reader of the released global model; the
aggregator itself is trusted with the updates). L2 sensitivity Delta of the aggregate:
  fedavg        2C / n
  trimmed_mean  2C / (n - 2k)   (sorting is 1-Lipschitz in l1 per coordinate, so the trimmed sum moves by
                                 at most |x_j - x'_j| per coordinate; summed in l2: <= ||x - x'|| <= 2C)
  krum          2C              (the output is one clipped update)
Accountant: Renyi DP of the Gaussian mechanism, eps_alpha = T * alpha / (2 sigma^2) for T rounds at full
participation (no subsampling amplification), converted with eps = min_alpha eps_alpha + ln(1/delta)/(alpha-1)
(Mironov 2017, Prop. 3). P10 adds reference-value tests and the per-epsilon sigma table.
"""
from __future__ import annotations

import numpy as np

ALPHAS = np.concatenate([np.linspace(1.01, 10, 900), np.linspace(10.1, 1000, 5000)])


def sensitivity(aggregator: str, n: int, f: int, clip: float) -> float:
    if aggregator == "fedavg":
        return 2 * clip / n
    if aggregator in ("trimmed_mean", "trimmed_mean_025"):
        k = f if aggregator == "trimmed_mean" else int(np.floor(0.25 * n))
        return 2 * clip / (n - 2 * k)
    if aggregator == "krum":
        return 2 * clip
    raise ValueError(f"no DP sensitivity defined for {aggregator}")


def epsilon(sigma: float, rounds: int, delta: float) -> float:
    rdp = rounds * ALPHAS / (2 * sigma ** 2)
    return float(np.min(rdp + np.log(1 / delta) / (ALPHAS - 1)))


def sigma_for(eps: float, rounds: int, delta: float, lo: float = 1e-3, hi: float = 1e4) -> float:
    """Smallest noise multiplier with epsilon(sigma) <= eps (bisection; epsilon is decreasing in sigma)."""
    for _ in range(200):
        mid = (lo + hi) / 2
        if epsilon(mid, rounds, delta) > eps:
            lo = mid
        else:
            hi = mid
    return hi

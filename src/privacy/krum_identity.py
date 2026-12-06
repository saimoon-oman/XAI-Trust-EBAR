"""Randomized top-m Krum (P10.2; minimal version written in P07 for the E9 smoke).

Select one client uniformly among the m lowest Krum scores (m = 1 is plain Krum). Selection entropy per
round is log2(m) bits by construction; P10 adds the identity-leak metrics.
"""
from __future__ import annotations

import numpy as np

from fl.aggregators_v2 import AggResult, _as2d, krum_scores, krum_valid


def randomized_krum(U, f: int, m: int, rng: np.random.Generator) -> AggResult:
    U = _as2d(U)
    n = U.shape[0]
    if not krum_valid(n, f):
        return AggResult(None, [], None, valid=False, info={"reason": "Krum needs n >= 2f+3"})
    s = krum_scores(U, f)
    top = [int(i) for i in np.argsort(s, kind="stable")[:m]]
    i = top[int(rng.integers(len(top)))]
    return AggResult(U[i].copy(), [i], s.tolist(), info={"candidates": sorted(top)})

"""Paired TOST on seed-matched differences (pre-registration §4: delta = 0.02 F1, alpha = 0.05)."""
from __future__ import annotations

import numpy as np
from statsmodels.stats.weightstats import ttost_paired


def tost_paired(a, b, delta: float = 0.02, alpha: float = 0.05) -> dict:
    """Equivalence of mean(a - b) within (-delta, +delta). p = max of the two one-sided p-values."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, d[0]) :   # zero variance: t undefined; decide on the constant difference
        eq = bool(abs(d[0]) < delta)
        return {"n": len(d), "mean_diff": float(d.mean()), "p": 0.0 if eq else 1.0, "equivalent": eq,
                "note": "zero-variance differences"}
    p, lo, hi = ttost_paired(a, b, -delta, delta)
    return {"n": len(d), "mean_diff": float(d.mean()), "p": float(p), "p_lower": float(lo[1]), "p_upper": float(hi[1]),
            "equivalent": bool(p < alpha)}

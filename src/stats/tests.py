"""Seed-paired Wilcoxon signed-rank, matched-pairs rank-biserial r, Holm correction (pre-registration §4)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wilcoxon


def rank_biserial(a, b) -> float:
    """Matched-pairs rank-biserial r = (W+ - W-) / (W+ + W-) over non-zero differences (zero_method='wilcox')."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def paired_wilcoxon(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.all(d == 0):
        return {"n": len(d), "stat": float("nan"), "p": 1.0, "r": 0.0, "mean_diff": 0.0}
    res = wilcoxon(a, b, method="auto", zero_method="wilcox", alternative="two-sided")
    return {"n": len(d), "stat": float(res.statistic), "p": float(res.pvalue), "r": rank_biserial(a, b),
            "mean_diff": float(d.mean())}


def holm(pvals, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down. Returns (adjusted p, reject) in the input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        adj[k] = running
    return adj, adj <= alpha

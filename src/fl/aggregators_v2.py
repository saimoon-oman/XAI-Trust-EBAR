"""Byzantine-robust aggregators v2 (P07.1).

Shared interface: ``agg(U, f) -> AggResult`` where ``U`` is an (n, d) array of flat client *updates*
(local weights minus the current global weights) and ``f`` the number of Byzantine clients the server
is told to tolerate (the true f, as in CSDE). The server adds ``AggResult.vector`` to the global weights.

  fedavg          uniform mean (client sizes are capped equal at 1,000 rows, and a Byzantine client
                  could lie about its size, so no size weighting)
  krum            Blanchard et al. 2017; valid only if n >= 2f + 3
  multikrum       m = n - f lowest Krum scores averaged; valid only if n >= 2f + 3
  median          coordinate-wise median (Yin et al. 2018)
  trimmed_mean    coordinate-wise, k = f values trimmed per side (beta = f/n); trimmed_mean_025 is the
                  CSDE variant with fixed beta = 0.25 (k = floor(0.25 n))
  bulyan          El Mhamdi et al. 2018; valid only if n >= 4f + 3; theta = n - 2f clients picked by
                  iterated Krum, then per coordinate the beta = theta - 2f values closest to the median
                  are averaged
  CenteredClipping  Karimireddy et al. 2021, tau = 10, 1 iteration. Reference point v = the previous
                  round's aggregate update (server momentum; v = 0 in round 0):
                  v <- v + mean_i clip(u_i - v, tau), clip(z) = z * min(1, tau / ||z||).

An aggregator outside its validity regime returns ``AggResult(valid=False)`` and must not be run.
Ties are broken by client index (stable sorts), so results are deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AggResult:
    vector: np.ndarray | None
    selected: list[int]
    scores: list[float] | None = None
    valid: bool = True
    info: dict = field(default_factory=dict)


def _invalid(reason: str) -> AggResult:
    return AggResult(None, [], None, valid=False, info={"reason": reason})


def _as2d(U) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64)
    if U.ndim != 2 or U.shape[0] == 0:
        raise ValueError("U must be a non-empty (n, d) array")
    return U


def krum_valid(n: int, f: int) -> bool:
    return n >= 2 * f + 3


def bulyan_valid(n: int, f: int) -> bool:
    return n >= 4 * f + 3


def _sq_dists(U: np.ndarray) -> np.ndarray:
    g = U @ U.T
    nrm = np.diag(g)
    d = np.maximum(nrm[:, None] + nrm[None, :] - 2 * g, 0.0)
    np.fill_diagonal(d, 0.0)
    return d


def krum_scores(U: np.ndarray, f: int) -> np.ndarray:
    """Sum of squared distances to the n - f - 2 nearest other clients (at least 1 neighbour)."""
    n = U.shape[0]
    k = max(n - f - 2, 1)
    d = _sq_dists(U)
    np.fill_diagonal(d, np.inf)
    return np.sort(d, axis=1)[:, :k].sum(axis=1)


def fedavg(U, f: int = 0) -> AggResult:
    U = _as2d(U)
    return AggResult(U.mean(axis=0), list(range(U.shape[0])))


def krum(U, f: int, force: bool = False) -> AggResult:
    """force=True runs outside the validity regime (E6 validity map) as long as n - f - 2 >= 1."""
    U = _as2d(U)
    n = U.shape[0]
    if not (krum_valid(n, f) or (force and n - f - 2 >= 1)):
        return _invalid(f"Krum needs n >= 2f+3 (n={n}, f={f})")
    s = krum_scores(U, f)
    i = int(np.argsort(s, kind="stable")[0])
    return AggResult(U[i].copy(), [i], s.tolist())


def multikrum(U, f: int, m: int | None = None, force: bool = False) -> AggResult:
    U = _as2d(U)
    n = U.shape[0]
    if not (krum_valid(n, f) or (force and n - f - 2 >= 1)):
        return _invalid(f"Multi-Krum needs n >= 2f+3 (n={n}, f={f})")
    m = n - f if m is None else m
    s = krum_scores(U, f)
    sel = sorted(int(i) for i in np.argsort(s, kind="stable")[:m])
    return AggResult(U[sel].mean(axis=0), sel, s.tolist(), info={"m": m})


def median(U, f: int = 0) -> AggResult:
    U = _as2d(U)
    return AggResult(np.median(U, axis=0), list(range(U.shape[0])))


def _trim(U: np.ndarray, k: int) -> np.ndarray:
    n = U.shape[0]
    if n - 2 * k < 1:
        raise ValueError(f"cannot trim {k} per side from {n} clients")
    S = np.sort(U, axis=0)
    return S[k:n - k].mean(axis=0)


def trimmed_mean(U, f: int, beta: float | None = None) -> AggResult:
    """beta = f/n by default (k = f per side); pass beta for the fixed-ratio variant."""
    U = _as2d(U)
    n = U.shape[0]
    k = f if beta is None else int(np.floor(beta * n))
    if n - 2 * k < 1:
        return _invalid(f"trimmed mean needs n > 2k (n={n}, k={k})")
    return AggResult(_trim(U, k), list(range(n)), info={"k": k})


def trimmed_mean_025(U, f: int = 0) -> AggResult:
    return trimmed_mean(U, f, beta=0.25)


def bulyan(U, f: int, force: bool = False) -> AggResult:
    """force=True runs outside the validity regime as long as beta = n - 4f >= 1."""
    U = _as2d(U)
    n = U.shape[0]
    if not (bulyan_valid(n, f) or (force and n - 4 * f >= 1)):
        return _invalid(f"Bulyan needs n >= 4f+3 (n={n}, f={f})")
    theta = n - 2 * f
    remaining = list(range(n))
    selected: list[int] = []
    while len(selected) < theta:
        s = krum_scores(U[remaining], f)
        j = remaining[int(np.argsort(s, kind="stable")[0])]
        selected.append(j)
        remaining.remove(j)
    S = U[sorted(selected)]
    beta = theta - 2 * f
    med = np.median(S, axis=0)
    order = np.argsort(np.abs(S - med), axis=0, kind="stable")[:beta]
    vec = np.take_along_axis(S, order, axis=0).mean(axis=0)
    return AggResult(vec, sorted(selected), info={"theta": theta, "beta": beta})


def clip(z: np.ndarray, tau: float) -> np.ndarray:
    nz = np.linalg.norm(z, axis=-1, keepdims=True)
    return z * np.minimum(1.0, tau / np.maximum(nz, 1e-12))


class CenteredClipping:
    """Stateful: remembers the previous aggregate as the reference point (server momentum)."""

    def __init__(self, tau: float = 10.0, iters: int = 1):
        self.tau, self.iters = tau, iters
        self.v: np.ndarray | None = None

    def __call__(self, U, f: int = 0) -> AggResult:
        U = _as2d(U)
        v = np.zeros(U.shape[1]) if self.v is None else self.v.copy()
        clipped = [int(i) for i in np.flatnonzero(np.linalg.norm(U - v, axis=1) > self.tau)]
        for _ in range(self.iters):
            v = v + clip(U - v, self.tau).mean(axis=0)
        self.v = v.copy()
        return AggResult(v, list(range(U.shape[0])), info={"clipped": clipped})


class AKRepW:
    """X6 baseline: our reading of Ajakwe & Kim (ICTC 2025) reputation-weighted aggregation, fixed in
    docs/preregistration.md (X6) before any run. Stateful: per-client reputation r (init 1, EWMA rho)."""

    def __init__(self, rho: float = 0.2, cmax_factor: float = 3.0, outlier_factor: float = 2.0):
        self.rho, self.cmax_factor, self.outlier_factor = rho, cmax_factor, outlier_factor
        self.r: np.ndarray | None = None

    def __call__(self, U, f: int = 0) -> AggResult:
        U = _as2d(U)
        n = U.shape[0]
        if self.r is None:
            self.r = np.ones(n)
        norms = np.linalg.norm(U, axis=1)
        C = float(np.median(norms))
        Uc = U * np.minimum(1.0, C / np.maximum(norms, 1e-300))[:, None] if C > 0 else U.copy()
        chi = norms <= self.cmax_factor * C if C > 0 else np.ones(n, bool)
        m = np.median(Uc[chi], axis=0)
        d = np.linalg.norm(Uc - m, axis=1)
        md = float(np.median(d[chi]))
        outlier = d > self.outlier_factor * md if md > 0 else np.zeros(n, bool)
        w = chi * self.r
        if w.sum() <= 0:          # every admissible client at zero reputation: fall back to equal weights
            w = chi.astype(float)
        w = w / w.sum()
        vec = (w[:, None] * Uc).sum(axis=0)
        s = chi & ~outlier
        self.r = (1 - self.rho) * self.r + self.rho * s
        return AggResult(vec, [int(i) for i in np.flatnonzero(w > 0)],
                         info={"excluded": [int(i) for i in np.flatnonzero(~s)], "weights": w.tolist(), "C": C})


STATELESS = {"fedavg": fedavg, "krum": krum, "multikrum": multikrum, "median": median,
             "trimmed_mean": trimmed_mean, "trimmed_mean_025": trimmed_mean_025, "bulyan": bulyan}


def make(name: str, **kw):
    """Aggregator factory. 'cclip' and 'repgate' are stateful and get a fresh instance per run."""
    if name == "cclip":
        return CenteredClipping(**kw)
    if name == "akrepw":
        return AKRepW(**kw)
    if name == "repgate":
        from fl.repgate import RepGate
        return RepGate(**kw)
    return STATELESS[name]


def is_executable(name: str, n: int, f: int) -> bool:
    """Can run at all (forced past the validity regime)."""
    if name in ("krum", "multikrum"):
        return n - f - 2 >= 1
    if name == "bulyan":
        return n - 4 * f >= 1
    return is_valid(name, n, f)


def is_valid(name: str, n: int, f: int) -> bool:
    if name in ("krum", "multikrum"):
        return krum_valid(n, f)
    if name == "bulyan":
        return bulyan_valid(n, f)
    if name in ("trimmed_mean", "repgate"):
        return n > 2 * f
    return True

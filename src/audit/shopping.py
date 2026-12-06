"""Explanation-shopping attacks (P06.1, adversary A1) with explicit compute budgets.

Objective (lexicographic): maximise the rank of the TRUE top-1 feature (from the reference explainer),
then the Kendall-tau distance to the reference ranking. Ranks use |phi| (1 = most important).

  S1 background cherry-picking  greedy row swaps from a pool into the background (Laberge et al. 2023 style)
  S2 seed / M shopping          re-run the Monte-Carlo estimator with other seeds and M
  S3 model swap                 explain with another plausible model while p comes from the real one
  S4 explainer swap             shap_lite vs LIME vs shap Permutation; keep the best
  v2_residual                   EBAR: the operator may only choose among regulator-approved configs

Reference: shap.PermutationExplainer with an explicit seed and an Independent masker over a large background
(KernelExplainer draws from NumPy's global RNG, which CLAUDE.md rule 7 forbids). Missing inputs are imputed at
the model's training mean for LIME/shap (equivalent to the model's own NaN -> 0 after standardisation).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import kendalltau

from . import ebar
from .canon import canon_array, dequantise, htag
from .cas import CAS
from .model_io import ScoringModel


@dataclass
class Shop:
    phi: np.ndarray
    rank: int
    kendall: float
    evals: int
    info: dict = field(default_factory=dict)
    seconds: float = 0.0


def ranks(phi: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.abs(phi), kind="stable")
    r = np.empty(len(phi), dtype=int)
    r[order] = np.arange(1, len(phi) + 1)
    return r


def rank_of(phi: np.ndarray, j: int) -> int:
    return int(ranks(phi)[j])


def kendall_dist(phi: np.ndarray, ref: np.ndarray) -> float:
    tau = kendalltau(np.abs(phi), np.abs(ref)).statistic
    return 0.0 if not np.isfinite(tau) else float((1.0 - tau) / 2.0)


def objective(phi, j, ref) -> tuple[int, float]:
    return rank_of(phi, j), kendall_dist(phi, ref)


def _shop(phi, j, ref, evals, t0, **info) -> Shop:
    r, k = objective(phi, j, ref)
    return Shop(phi, r, k, evals, info, time.perf_counter() - t0)


def explain_det(model: ScoringModel, x, bg, M: int, seed: int) -> np.ndarray:
    from xai.shap_lite import local_shap_values
    return local_shap_values(model.predict_p, np.asarray(x, float), np.asarray(bg, float), n_samples=M,
                             mode="deterministic", rng=np.random.Generator(np.random.PCG64(seed)))


def _impute(model: ScoringModel, X):
    X = np.asarray(X, float)
    return np.where(np.isnan(X), model.mean, X)


def reference_phi(model: ScoringModel, x, bg_ref, seed: int, npermutations: int = 10) -> np.ndarray:
    import shap
    bgi = _impute(model, bg_ref)
    d = bgi.shape[1]
    masker = shap.maskers.Independent(bgi, max_samples=len(bgi))
    exp = shap.PermutationExplainer(model.predict_p, masker, seed=int(seed))
    return np.asarray(exp(_impute(model, x)[None, :], max_evals=npermutations * (2 * d + 1), silent=True).values[0], float)


def s1_background(model, x, bg0, pool, M, seed, j, ref, budget, rng) -> Shop:
    t0 = time.perf_counter()
    bg = np.array(bg0, float)
    best = explain_det(model, x, bg, M, seed)
    best_obj = objective(best, j, ref)
    evals = 1
    while evals < budget:
        cand = bg.copy()
        cand[int(rng.integers(len(cand)))] = pool[int(rng.integers(len(pool)))]
        phi = explain_det(model, x, cand, M, seed)
        evals += 1
        o = objective(phi, j, ref)
        if o > best_obj:
            bg, best, best_obj = cand, phi, o
    return _shop(best, j, ref, evals, t0, attack="S1")


def s2_seed(model, x, bg, j, ref, budget, rng, Ms=(10, 25, 50)) -> Shop:
    t0 = time.perf_counter()
    best, best_obj, info = None, None, {}
    for k in range(budget):
        M = Ms[k % len(Ms)]
        seed = int(rng.integers(2 ** 63))
        phi = explain_det(model, x, bg, M, seed)
        o = objective(phi, j, ref)
        if best_obj is None or o > best_obj:
            best, best_obj, info = phi, o, {"M": M, "seed": seed}
    return _shop(best, j, ref, budget, t0, attack="S2", **info)


def s3_model(alt_models, x, bg, M, seed, j, ref) -> Shop:
    t0 = time.perf_counter()
    cands = [explain_det(m, x, bg, M, seed) for m in alt_models]
    i = max(range(len(cands)), key=lambda k: objective(cands[k], j, ref))
    return _shop(cands[i], j, ref, len(cands), t0, attack="S3", model_index=i)


def s4_explainer(model, x, bg, M, seed, j, ref, rng, lime_samples: int = 1000, perm_evals: int = 0) -> Shop:
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    t0 = time.perf_counter()
    bgi, xi = _impute(model, bg), _impute(model, x)
    d = len(xi)
    cands = {"shap_lite": explain_det(model, x, bg, M, seed)}
    lime = LimeTabularExplainer(bgi, mode="regression", discretize_continuous=False, random_state=int(rng.integers(2 ** 31)))
    e = lime.explain_instance(xi, lambda Z: model.predict_p(Z), num_features=d, num_samples=lime_samples)
    v = np.zeros(d)
    for f, wgt in e.as_map()[next(iter(e.as_map()))]:
        v[f] = wgt
    cands["lime"] = v
    masker = shap.maskers.Independent(bgi, max_samples=len(bgi))
    pe = shap.PermutationExplainer(model.predict_p, masker, seed=int(rng.integers(2 ** 31)))
    cands["shap_permutation"] = np.asarray(pe(xi[None, :], max_evals=perm_evals or 2 * (2 * d + 1), silent=True).values[0], float)
    name = max(cands, key=lambda k: objective(cands[k], j, ref))
    return _shop(cands[name], j, ref, len(cands), t0, attack="S4", explainer=name)


def v2_residual(model, x, approved, uav_id: str, ctr: int, j, ref) -> Shop:
    """EBAR: honest explanation under each concurrently valid approved config; the operator keeps the best.
    ``approved`` = [(cfg, cfg_id, background_array), ...]."""
    t0 = time.perf_counter()
    xq = dequantise(canon_array(x))
    cands = []
    for cfg, cid, bg in approved:
        cands.append((ebar.explain(model, xq, dequantise(canon_array(bg)), cfg, ebar.derive_seed(cid, uav_id, ctr)), cid))
    i = max(range(len(cands)), key=lambda k: objective(cands[k][0], j, ref))
    return _shop(cands[i][0], j, ref, len(cands), t0, attack="v2_residual", cfg_id=cands[i][1])


def commit_shopped(cas: CAS, record: dict, phi: np.ndarray) -> dict:
    """Operator commits a shopped phi under the registered config: new hPhi, manifest and casPtr (all other
    fields unchanged). The chaincode accepts it (it cannot see phi); RAP must not."""
    r = dict(record)
    r["hPhi"] = cas.put_tagged("phi", canon_array(phi))
    core = {k: r[k] for k in ebar.CORE_FIELDS}
    manifest = {"record": core, "objects": {"win": r["hWin"], "theta": r["modelId"], "bg": r["hBg"], "phi": r["hPhi"]}}
    r["casPtr"] = cas.put_tagged("manifest", manifest)
    return r

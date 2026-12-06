"""X9 helpers: anytime best-so-far and counter grinding (exploratory)."""
import numpy as np

from audit import ebar
from audit.canon import canon_array, dequantise
from audit.model_io import ScoringModel
from experiments.v2.x9_budget import anytime, grind


def test_anytime_records_best_so_far_and_its_index():
    objs = [(1, 0.1), (3, 0.0), (2, 0.9), (3, 0.5), (1, 0.0)]
    out = anytime(objs, budgets=(1, 3, 5))
    assert out[1] == ((1, 0.1), 0)
    assert out[3] == ((3, 0.0), 1)
    assert out[5] == ((3, 0.5), 3)                  # lexicographic objective, later tie-break on kendall


def test_anytime_is_monotone():
    rng = np.random.Generator(np.random.PCG64(0))
    objs = [(int(rng.integers(1, 9)), float(rng.random())) for _ in range(200)]
    out = anytime(objs, budgets=(10, 100, 200))
    assert out[10][0] <= out[100][0] <= out[200][0]


def _model(d=6):
    g = np.random.Generator(np.random.PCG64(1))
    raw = ScoringModel([g.normal(size=(d, 4)), g.normal(size=(4, 1))], [np.zeros(4), np.zeros(1)], np.zeros(d), np.ones(d))
    return ScoringModel.from_theta(raw.theta_obj())


def test_grind_uses_the_honest_ebar_explanation_at_each_counter():
    m, g = _model(), np.random.Generator(np.random.PCG64(2))
    x, bg = dequantise(canon_array(g.normal(size=6))), dequantise(canon_array(g.normal(size=(8, 6))))
    cfg = ebar.explainer_config(M=10, h_bg=ebar.htag("bg", canon_array(bg)), lib_hash="t", valid_from_ms=0, valid_to_ms=1)
    cid = ebar.cfg_id(cfg)
    ref = g.normal(size=6)
    j = int(np.argmax(np.abs(ref)))
    at = lambda c: ebar.explain(m, x, bg, cfg, ebar.derive_seed(cid, "u1", c))
    objs = grind(at, j, ref, ctr0=5, budget=4)
    assert len(objs) == 4
    from audit.shopping import objective
    assert objs[2] == objective(at(7), j, ref)      # counter ctr0 + 2
    assert grind(at, j, ref, 5, 4) == objs          # deterministic: the auditor can recompute every candidate

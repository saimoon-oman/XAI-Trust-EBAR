"""X10: PyTorch re-implementation of the registered scoring model (exploratory GPU replay study)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from audit import ebar  # noqa: E402
from audit.canon import canon_array, dequantise, quantise  # noqa: E402
from audit.model_io import ScoringModel  # noqa: E402
from audit.torch_replay import TorchScoringModel, compare_record  # noqa: E402


def _model(d=7):
    g = np.random.Generator(np.random.PCG64(3))
    raw = ScoringModel([g.normal(size=(d, 5)), g.normal(size=(5, 3)), g.normal(size=(3, 1))],
                       [g.normal(size=5), g.normal(size=3), g.normal(size=1)], g.normal(size=d), np.abs(g.normal(size=d)) + .1)
    return ScoringModel.from_theta(raw.theta_obj())


def test_cpu_float64_matches_numpy_closely():
    m = _model()
    t = TorchScoringModel.from_theta(m.theta_obj(), device="cpu", dtype="float64")
    X = np.random.Generator(np.random.PCG64(4)).normal(size=(50, 7))
    X[3, 2] = np.nan                                     # missing input: imputed at the training mean, as NumPy
    assert np.max(np.abs(t.predict_p(X) - m.predict_p(X))) < 1e-12


def test_float32_is_a_different_computation():
    m = _model()
    t = TorchScoringModel.from_theta(m.theta_obj(), device="cpu", dtype="float32")
    X = np.random.Generator(np.random.PCG64(5)).normal(size=(50, 7))
    d = np.abs(t.predict_p(X) - m.predict_p(X))
    assert d.max() < 1e-5 and d.max() > 0


def test_rejects_unknown_architecture():
    obj = dict(_model().theta_obj(), arch="other")
    with pytest.raises(ValueError):
        TorchScoringModel.from_theta(obj, device="cpu", dtype="float64")


def test_compare_record_reports_match_and_deviation():
    m = _model()
    g = np.random.Generator(np.random.PCG64(6))
    x, bg = dequantise(canon_array(g.normal(size=7))), dequantise(canon_array(g.normal(size=(6, 7))))
    cfg = ebar.explainer_config(M=10, h_bg=ebar.htag("bg", canon_array(bg)), lib_hash="t", valid_from_ms=0, valid_to_ms=1)
    seed = ebar.derive_seed(ebar.cfg_id(cfg), "u", 1)
    p_q = quantise(m.predict_p(x[None, :])[0])
    phi = canon_array(ebar.explain(m, x, bg, cfg, seed))
    t = TorchScoringModel.from_theta(m.theta_obj(), device="cpu", dtype="float64")
    r = compare_record(t, m, x, bg, cfg, seed, p_q, phi)
    assert set(r) == {"p_match", "phi_match", "p_dev", "phi_dev"}
    assert r["p_dev"] < 1e-12 and r["phi_dev"] < 1e-12
    bad = compare_record(t, m, x, bg, cfg, seed, p_q + 1, phi)
    assert bad["p_match"] is False

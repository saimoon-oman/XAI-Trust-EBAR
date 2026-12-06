"""X17: a gradient-boosted tree model in the audit layer (docs/preregistration.md "X15-X19"). Written before the code.

The tree model is registered as canonical JSON whose thresholds and leaf values are exact float64 bit patterns
(16 hex characters each), so the registered model and the fitted model make the same decisions. RAP rebuilds the model
from the theta object, dispatching on its "arch" field.
"""
import json

import numpy as np
import pytest

from audit import ebar
from audit.canon import canon_array, canon_json, dequantise
from audit.cas import CAS
from audit.model_io import ScoringModel, TreeScoringModel, model_from_theta
from audit.rap import replay
from chain.mock_ledger_v2 import MockLedgerV2

T0 = 1_780_000_000_000
E = {"Org1MSP", "Org2MSP"}


def _fit(seed=3, n=600, d=7, nan_frac=0.05, **kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    g = np.random.Generator(np.random.PCG64(seed))
    X = g.normal(size=(n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] ** 2 - X[:, 2] * X[:, 3] + g.normal(scale=0.5, size=n) > 0.3).astype(int)
    X[g.random(size=X.shape) < nan_frac] = np.nan
    m = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15, random_state=seed, early_stopping=False, **kw).fit(X, y)
    return m, X, g


def test_float_bits_round_trip_exactly():
    from audit.model_io import f64_from_hex, f64_to_hex
    v = np.array([0.0, -0.0, 1.0, -2.5, np.pi, 1e-300, -1e300, np.inf, -np.inf, 5e-324])
    h = f64_to_hex(v)
    assert all(isinstance(s, str) and len(s) == 16 for s in h)
    back = f64_from_hex(h)
    assert back.tobytes() == v.tobytes()


def test_tree_model_matches_sklearn():
    m, X, g = _fit()
    tm = TreeScoringModel.from_sklearn(m)
    Xt = np.vstack([X[:200], g.normal(size=(200, X.shape[1]))])
    Xt[g.random(size=Xt.shape) < 0.1] = np.nan
    np.testing.assert_allclose(tm.predict_p(Xt), m.predict_proba(Xt)[:, 1], rtol=0, atol=1e-9)


def test_tree_model_matches_sklearn_with_class_weight():
    m, X, _ = _fit(seed=5, class_weight="balanced")
    tm = TreeScoringModel.from_sklearn(m)
    np.testing.assert_allclose(tm.predict_p(X), m.predict_proba(X)[:, 1], rtol=0, atol=1e-9)


def test_theta_round_trip_is_bit_identical_and_canonical():
    m, X, _ = _fit()
    tm = TreeScoringModel.from_sklearn(m)
    obj = tm.theta_obj()
    assert obj["arch"] == TreeScoringModel.ARCH
    canon_json(obj)                                               # must be canonical-encodable (no raw floats)
    tm2 = model_from_theta(json.loads(json.dumps(obj)))
    assert isinstance(tm2, TreeScoringModel)
    assert tm2.predict_p(X).tobytes() == tm.predict_p(X).tobytes()
    assert tm2.theta_obj() == obj


def test_model_from_theta_dispatch():
    g = np.random.Generator(np.random.PCG64(1))
    mlp = ScoringModel([g.normal(size=(3, 2)), g.normal(size=(2, 1))], [np.zeros(2), np.zeros(1)], np.zeros(3), np.ones(3))
    assert isinstance(model_from_theta(mlp.theta_obj()), ScoringModel)
    with pytest.raises(ValueError):
        model_from_theta({"arch": "unknown"})
    m, _, _ = _fit()
    bad = TreeScoringModel.from_sklearn(m).theta_obj()
    bad["trees"][0]["thr"] = bad["trees"][0]["thr"][:-1]          # malformed: arrays of unequal length
    with pytest.raises(ValueError):
        model_from_theta(bad)


def _ledger_with_tree(tmp_path):
    m, X, g = _fit()
    tm = TreeScoringModel.from_sklearn(m)
    cas = CAS(tmp_path / "cas")
    mid = cas.put_tagged("theta", tm.theta_obj())
    tm = model_from_theta(cas.get_tagged(mid, "theta"))
    bg = dequantise(canon_array(np.nan_to_num(X[:16])))
    cfg = ebar.explainer_config(M=8, h_bg=cas.put_tagged("bg", canon_array(bg)), lib_hash="t",
                                valid_from_ms=T0 - 10**6, valid_to_ms=T0 + 10**8, seed_rule=ebar.SEED_RULE_V2)
    led = MockLedgerV2()
    cid = led.register_explainer_config(cfg, "Org2MSP")
    led.register_model(ebar.model_registry_entry(mid, 1, "central", ["00" * 32], [0.0], None), E)
    recs = [ebar.build_record(cas, uav_id="u1", ctr=c, ts_client_ms=T0 + 1000 * c, window=X[200 + c], model=tm,
                              model_id=mid, rnd=1, agg_id="central", cfg=cfg, cfg_id=cid, bg=bg) for c in (1, 2)]
    for r in recs:
        led.record_decision(r, r["tsClient"] + 100, E)
    return led, cas, recs, tm


def test_rap_accepts_tree_records(tmp_path):
    led, cas, recs, _ = _ledger_with_tree(tmp_path)
    for r in recs:
        v = replay(r, led.view(), cas)
        assert v.accept, v


def test_rap_detects_tampered_tree_model(tmp_path):
    from audit.canon import tagged_bytes
    led, cas, recs, tm = _ledger_with_tree(tmp_path)
    obj = tm.theta_obj()
    leaf = obj["trees"][0]["value"]
    k = next(i for i, s in enumerate(leaf) if s != "0000000000000000")
    leaf[k] = ebar_hex_nudge(leaf[k])
    p = cas.path(recs[0]["modelId"])                              # operator swaps the stored model bytes
    p.chmod(0o644)
    p.write_bytes(tagged_bytes("theta", obj))
    v = replay(recs[0], led.view(), cas)
    assert (v.accept, v.kind, v.field) == (False, "TAMPER", "modelId")


def test_rap_detects_shopped_phi_on_tree_record(tmp_path):
    from audit.shopping import commit_shopped
    led, cas, recs, _ = _ledger_with_tree(tmp_path)
    v = replay(commit_shopped(cas, dict(recs[0]), np.zeros(7)), led.view(), cas)
    assert (v.accept, v.kind, v.field) == (False, "NONDETERMINISM", "hPhi")   # as for MLP records (test_audit_shopping)


def ebar_hex_nudge(h: str) -> str:
    from audit.model_io import f64_from_hex, f64_to_hex
    return f64_to_hex(f64_from_hex([h]) + 0.25)[0]

"""Seed rules (X9b): v1 per decision (cfgId, uavId, ctr) and v2 per approved config (cfgId only)."""
import numpy as np
import pytest

from audit import ebar
from audit.canon import canon_array, dequantise
from audit.cas import CAS
from audit.model_io import ScoringModel
from audit.rap import replay


def _model(d=6):
    g = np.random.Generator(np.random.PCG64(11))
    raw = ScoringModel([g.normal(size=(d, 4)), g.normal(size=(4, 1))], [np.zeros(4), np.zeros(1)], np.zeros(d), np.ones(d))
    return ScoringModel.from_theta(raw.theta_obj())


def _cfg(rule, bg):
    return ebar.explainer_config(M=10, h_bg=ebar.htag("bg", canon_array(bg)), lib_hash="t", valid_from_ms=0,
                                 valid_to_ms=2 ** 53 - 1, seed_rule=rule)


def test_default_rule_is_the_frozen_v1_rule():
    bg = np.zeros((4, 6))
    assert ebar.explainer_config(M=10, h_bg="x", lib_hash="t", valid_from_ms=0, valid_to_ms=1)["seedRule"] == ebar.SEED_RULE_V1
    c = _cfg(ebar.SEED_RULE_V1, bg)
    cid = ebar.cfg_id(c)
    assert ebar.seed_for(c, cid, "u", 3) == ebar.derive_seed(cid, "u", 3)


def test_v2_seed_does_not_depend_on_uav_or_counter():
    c = _cfg(ebar.SEED_RULE_V2, np.zeros((4, 6)))
    cid = ebar.cfg_id(c)
    seeds = {ebar.seed_for(c, cid, u, k) for u in ("a", "b") for k in range(1, 50)}
    assert len(seeds) == 1


def test_rule_is_bound_in_cfg_id():
    bg = np.zeros((4, 6))
    assert ebar.cfg_id(_cfg(ebar.SEED_RULE_V1, bg)) != ebar.cfg_id(_cfg(ebar.SEED_RULE_V2, bg))


def test_unknown_rule_is_rejected():
    c = dict(_cfg(ebar.SEED_RULE_V2, np.zeros((4, 6))), seedRule="other")
    with pytest.raises(ValueError):
        ebar.seed_for(c, ebar.cfg_id(c), "u", 1)
    with pytest.raises(ValueError):
        _cfg("other", np.zeros((4, 6)))


class _Reg:
    def __init__(self, models, cfgs):
        self.models, self.cfgs = models, cfgs


@pytest.mark.parametrize("rule", ["v1", "v2"])
def test_rap_replays_records_under_each_rule(tmp_path, rule):
    rule = {"v1": ebar.SEED_RULE_V1, "v2": ebar.SEED_RULE_V2}[rule]
    m, g = _model(), np.random.Generator(np.random.PCG64(12))
    cas = CAS(tmp_path / "cas")
    bg = dequantise(canon_array(g.normal(size=(5, 6))))
    cas.put_tagged("bg", canon_array(bg))
    cfg = _cfg(rule, bg)
    cid = ebar.cfg_id(cfg)
    mid = cas.put_tagged("theta", m.theta_obj())
    entry = ebar.model_registry_entry(mid, 3, "fedavg", ["00" * 32], [0.0], None)
    reg = _Reg({mid: entry}, {cid: cfg})
    rec = ebar.build_record(cas, uav_id="u1", ctr=4, ts_client_ms=1, window=g.normal(size=6), model=m, model_id=mid,
                            rnd=3, agg_id="fedavg", cfg=cfg, cfg_id=cid, bg=bg)
    assert replay(rec, reg, cas).accept
    # the explanation stored under the record is the one of the config's own rule
    phi = ebar.explain(m, dequantise(cas.get_tagged(rec["hWin"], "win")), bg, cfg, ebar.seed_for(cfg, cid, "u1", 4))
    assert cas.get_tagged(rec["hPhi"], "phi") == canon_array(phi)


def test_rap_rejects_a_registered_config_with_unknown_rule(tmp_path):
    m, g = _model(), np.random.Generator(np.random.PCG64(13))
    cas = CAS(tmp_path / "cas")
    bg = dequantise(canon_array(g.normal(size=(5, 6))))
    cfg = _cfg(ebar.SEED_RULE_V2, bg)
    cid = ebar.cfg_id(cfg)
    mid = cas.put_tagged("theta", m.theta_obj())
    entry = ebar.model_registry_entry(mid, 3, "fedavg", ["00" * 32], [0.0], None)
    rec = ebar.build_record(cas, uav_id="u1", ctr=1, ts_client_ms=1, window=g.normal(size=6), model=m, model_id=mid,
                            rnd=3, agg_id="fedavg", cfg=cfg, cfg_id=cid, bg=bg)
    bad = dict(cfg, seedRule="other")
    v = replay(rec, _Reg({mid: entry}, {cid: bad}), cas)
    assert not v.accept                       # registry config no longer hashes to cfgId -> TAMPER before replay

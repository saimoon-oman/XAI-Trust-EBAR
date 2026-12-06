"""P04.2/P04.4-P04.6 tests: deterministic explainer, EBAR builder, Replay Audit Protocol, mock ledger v2.
Written before the modules are used in experiments (CLAUDE.md rule 9). Synthetic model and data only."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit import ebar  # noqa: E402
from audit.canon import canon_array, htag  # noqa: E402
from audit.cas import CAS  # noqa: E402
from audit.model_io import ScoringModel  # noqa: E402
from audit.rap import check_omission, replay  # noqa: E402
from chain.mock_ledger_v2 import LedgerReject, MockLedgerV2  # noqa: E402
from models.mlp_trust import MLPTrust  # noqa: E402
from xai.shap_lite import local_shap_values  # noqa: E402

D = 8
T0 = 1_780_000_000_000  # unix ms
ENDORSE_REC = {"Org1MSP", "Org3MSP"}


def _model(seed=0):
    m = MLPTrust(input_dim=D, hidden_dims=(6, 4), seed=seed)
    rng = np.random.Generator(np.random.PCG64(seed))
    return ScoringModel.from_mlp(m, mean=rng.normal(size=D), std=np.abs(rng.normal(size=D)) + 0.5)


@pytest.fixture()
def world(tmp_path):
    cas = CAS(tmp_path / "cas")
    ledger = MockLedgerV2()
    model = _model()
    theta_id = cas.put_tagged("theta", model.theta_obj())
    rng = np.random.Generator(np.random.PCG64(1))
    bg = rng.normal(size=(5, D))
    h_bg = cas.put_tagged("bg", canon_array(bg))
    cfg = ebar.explainer_config(M=6, h_bg=h_bg, lib_hash="0" * 64, valid_from_ms=T0 - 10**7, valid_to_ms=T0 + 10**9)
    cfg_id = ledger.register_explainer_config(cfg, creator_msp="Org2MSP")
    entry = ebar.model_registry_entry(theta_id, rnd=3, agg_id="fedavg", update_digests=[htag("upd", {"k": i}) for i in range(4)],
                                      anomaly_scores=[0.1, 0.2, 0.3, 0.4], prev_model_id=None)
    ledger.register_model(entry, endorsers={"Org1MSP", "Org2MSP"})
    model = ScoringModel.from_theta(cas.get_tagged(theta_id, "theta"))
    window = rng.normal(size=D)
    window[2] = np.nan  # a missing channel, imputed explicitly by the model
    rec = ebar.build_record(cas, uav_id="d1f003", ctr=1, ts_client_ms=T0, window=window, model=model, model_id=theta_id,
                            rnd=3, agg_id="fedavg", cfg=cfg, cfg_id=cfg_id, bg=bg)
    ledger.record_decision(rec, tx_ts_ms=T0 + 500, endorsers=ENDORSE_REC)
    rec2 = ebar.build_record(cas, uav_id="d1f003", ctr=2, ts_client_ms=T0 + 1000, window=rng.normal(size=D), model=model,
                             model_id=theta_id, rnd=3, agg_id="fedavg", cfg=cfg, cfg_id=cfg_id, bg=bg)
    return dict(cas=cas, ledger=ledger, model=model, theta_id=theta_id, bg=bg, cfg=cfg, cfg_id=cfg_id, rec=rec, rec2=rec2, window=window)


# ---------------- deterministic explainer and seed ----------------
def test_deterministic_explainer_bit_identical_over_100_repeats():
    m = _model()
    rng = np.random.Generator(np.random.PCG64(5))
    x, bg = rng.normal(size=D), rng.normal(size=(4, D))
    ref = local_shap_values(m.predict_p, x, bg, n_samples=6, mode="deterministic", rng=np.random.Generator(np.random.PCG64(42)))
    for _ in range(100):
        phi = local_shap_values(m.predict_p, x, bg, n_samples=6, mode="deterministic", rng=np.random.Generator(np.random.PCG64(42)))
        assert phi.tobytes() == ref.tobytes()


def test_deterministic_explainer_efficiency_identity():
    """Each permutation telescopes: sum(phi) = f(x) - mean over drawn background rows of f(bg)."""
    m = _model()
    rng = np.random.Generator(np.random.PCG64(6))
    x, bg = rng.normal(size=D), rng.normal(size=(1, D))
    phi = local_shap_values(m.predict_p, x, bg, n_samples=5, mode="deterministic", rng=np.random.Generator(np.random.PCG64(0)))
    assert phi.sum() == pytest.approx(m.predict_p(x[None])[0] - m.predict_p(bg)[0], abs=1e-12)


def test_deterministic_mode_requires_generator_and_legacy_unchanged():
    m = _model()
    x, bg = np.zeros(D), np.ones((2, D))
    with pytest.raises(ValueError):
        local_shap_values(m.predict_p, x, bg, n_samples=2, mode="deterministic")
    a = local_shap_values(m.predict_p, x, bg, n_samples=3, seed=1)
    b = local_shap_values(m.predict_p, x, bg, n_samples=3, seed=1, mode="legacy")
    assert np.array_equal(a, b)


def test_seed_rule_is_deterministic_and_sensitive():
    s = ebar.derive_seed("a" * 64, "d1f003", 1)
    assert s == ebar.derive_seed("a" * 64, "d1f003", 1) and 0 <= s < 2 ** 64
    assert s != ebar.derive_seed("a" * 64, "d1f003", 2)
    assert s != ebar.derive_seed("b" * 64, "d1f003", 1)
    assert ebar.derive_seed("a" * 64, "d1", 23) != ebar.derive_seed("a" * 64, "d12", 3)  # separators prevent ambiguity


def test_different_ctr_gives_different_phi(world):
    w = world
    phi1 = ebar.explain(w["model"], w["window"], w["bg"], w["cfg"], ebar.derive_seed(w["cfg_id"], "d1f003", 1))
    phi2 = ebar.explain(w["model"], w["window"], w["bg"], w["cfg"], ebar.derive_seed(w["cfg_id"], "d1f003", 2))
    assert not np.array_equal(phi1, phi2)


# ---------------- model serialisation ----------------
def test_theta_roundtrip_is_exact_and_imputes_nan_explicitly():
    m = _model()
    m2 = ScoringModel.from_theta(m.theta_obj())
    assert m2.theta_obj() == m.theta_obj()
    X = np.random.Generator(np.random.PCG64(2)).normal(size=(3, D))
    assert np.array_equal(m.predict_p(X), m2.predict_p(X))
    Xn = X.copy(); Xn[0, 1] = np.nan
    Xi = X.copy(); Xi[0, 1] = m.mean[1]  # NaN -> 0 after standardisation == feature at its training mean
    assert m.predict_p(Xn)[0] == pytest.approx(m.predict_p(Xi)[0], abs=1e-12)


# ---------------- EBAR builder ----------------
def test_record_is_schema_valid_and_binds_fields(world):
    rec, cas = world["rec"], world["cas"]
    ebar.validate_record(rec)
    assert rec["modelId"] == world["theta_id"] and rec["cfgId"] == world["cfg_id"] and rec["hBg"] == world["cfg"]["hBg"]
    assert rec["hCtx"] == htag("ctx", {"modelId": rec["modelId"], "cfgId": rec["cfgId"], "hWin": rec["hWin"], "p_q": rec["p_q"]})
    manifest = cas.get_tagged(rec["casPtr"], "manifest")
    assert manifest["record"] == {k: v for k, v in rec.items() if k != "casPtr"}
    assert world["cfg_id"] == htag("cfg", world["cfg"])


def test_model_registry_entry_has_merkle_root_of_updates():
    from audit.merkle import merkle_root
    ups = [htag("upd", {"k": i}) for i in range(5)]
    e = ebar.model_registry_entry("c" * 64, rnd=1, agg_id="krum", update_digests=ups, anomaly_scores=[0.5] * 5, prev_model_id="d" * 64)
    assert e["updRoot"] == merkle_root(ups) and e["anomalyScores_q"] == [500000] * 5 and e["modelId"] == e["hTheta"] == "c" * 64


# ---------------- RAP ----------------
def test_rap_accepts_honest_records(world):
    for r in (world["rec"], world["rec2"]):
        v = replay(r, world["ledger"].view(), world["cas"])
        assert v.accept and v.kind == "ACCEPT", v


FIELDS = ["v", "uavId", "ctr", "tsClient", "p_q", "hWin", "modelId", "round", "aggId", "cfgId", "hBg", "hPhi", "hCtx", "casPtr"]


def _tamper_value(field, rec, other):
    if field == "casPtr":
        return other["casPtr"]                       # point at another genuine bundle
    if field == "aggId":
        return "krum"
    if field == "uavId":
        return rec["uavId"] + "x"
    if isinstance(rec[field], int):
        return rec[field] + 1
    return "f" * 64 if rec[field] != "f" * 64 else "e" * 64


@pytest.mark.parametrize("field", FIELDS)
def test_rap_tamper_any_record_field(world, field):
    rec = copy.deepcopy(world["rec"])
    rec[field] = _tamper_value(field, rec, world["rec2"])
    v = replay(rec, world["ledger"].view(), world["cas"])
    assert not v.accept and v.kind == "TAMPER" and v.field == field, v


@pytest.mark.parametrize("obj_field", ["casPtr", "hWin", "modelId", "hBg", "hPhi"])
def test_rap_byte_flip_in_any_cas_object(world, obj_field):
    cas, rec = world["cas"], world["rec"]
    p = cas.path(rec[obj_field])
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    p.write_bytes(bytes(raw))
    v = replay(rec, world["ledger"].view(), cas)
    assert not v.accept and v.kind == "TAMPER" and v.field == obj_field, v


def test_rap_missing_object_is_unavailable(world):
    world["cas"].path(world["rec"]["hPhi"]).unlink()
    v = replay(world["rec"], world["ledger"].view(), world["cas"])
    assert v.kind == "UNAVAILABLE" and v.field == "hPhi"


def test_rap_nondeterminism_is_distinguished_from_tamper(world, monkeypatch):
    real_explain = ebar.explain
    monkeypatch.setattr(ebar, "explain", lambda *a, **k: real_explain(*a, **k) + 1e-3)
    v = replay(world["rec"], world["ledger"].view(), world["cas"])
    assert v.kind == "NONDETERMINISM" and v.field == "hPhi"
    monkeypatch.setattr(ebar, "explain", real_explain)
    real_pred = ScoringModel.predict_p
    monkeypatch.setattr(ScoringModel, "predict_p", lambda self, X: real_pred(self, X) + 1e-3)
    v = replay(world["rec"], world["ledger"].view(), world["cas"])
    assert v.kind == "NONDETERMINISM" and v.field == "p_q"


def test_rap_rejects_unregistered_model(world):
    view = world["ledger"].view()
    view.models.pop(world["theta_id"])
    v = replay(world["rec"], view, world["cas"])
    assert v.kind == "UNREGISTERED" and v.field == "modelId"


def test_rap_accepts_honest_record_after_model_is_superseded(world):
    """P4 completeness: an honest record committed under model m must still replay after a newer model is
    registered. Activity at commit time is enforced by the chaincode (INACTIVE_MODEL), not re-checked by RAP;
    RAP only requires that the model is registered (bug fix 2026-12-04: RAP used to reject superseded models)."""
    led = world["ledger"]
    other = _model(seed=9)
    tid = world["cas"].put_tagged("theta", other.theta_obj())
    led.register_model(ebar.model_registry_entry(tid, rnd=4, agg_id="fedavg", update_digests=["a" * 64], anomaly_scores=[0.0],
                                                 prev_model_id=world["theta_id"]), endorsers={"Org2MSP", "Org3MSP"})
    assert led.view().models[world["theta_id"]]["active"] is False
    v = replay(world["rec"], led.view(), world["cas"])
    assert v.accept and v.kind == "ACCEPT"
    # the ledger still refuses NEW records under the superseded model
    with pytest.raises(LedgerReject) as e:
        led.record_decision(world["rec2"], tx_ts_ms=T0 + 1500, endorsers=ENDORSE_REC)
    assert e.value.code == "INACTIVE_MODEL"


def test_omission_check_finds_gaps():
    assert check_omission([1, 2, 3, 4], expected=4) == []
    assert check_omission([1, 2, 4], expected=4) == [3]
    assert check_omission([1, 2], expected=4) == [3, 4]


# ---------------- mock ledger v2 ----------------
def _fresh(world, **changes):
    r = copy.deepcopy(world["rec2"])
    r.update(changes)
    return r


def test_ledger_accepts_valid_next_record(world):
    world["ledger"].record_decision(world["rec2"], tx_ts_ms=T0 + 1200, endorsers=ENDORSE_REC)
    assert [r["ctr"] for r in world["ledger"].records("d1f003")] == [1, 2]


@pytest.mark.parametrize("case,code", [
    ("unregistered_model", "UNREGISTERED_MODEL"),
    ("unregistered_cfg", "UNREGISTERED_CFG"),
    ("bad_counter", "BAD_COUNTER"),
    ("ts_skew", "TS_SKEW"),
])
def test_ledger_rejects_the_four_invalid_record_classes(world, case, code):
    led, tx = world["ledger"], T0 + 1200
    if case == "unregistered_model":
        r = _fresh(world, modelId="a" * 64)
    elif case == "unregistered_cfg":
        r = _fresh(world, cfgId="a" * 64)
    elif case == "bad_counter":
        r = _fresh(world, ctr=3)
    else:
        r, tx = world["rec2"], T0 + 1000 + 30_001
    with pytest.raises(LedgerReject) as e:
        led.record_decision(r, tx_ts_ms=tx, endorsers=ENDORSE_REC)
    assert e.value.code == code


def test_ledger_rejects_replayed_counter_and_bad_hctx(world):
    led = world["ledger"]
    with pytest.raises(LedgerReject) as e:
        led.record_decision(world["rec"], tx_ts_ms=T0 + 600, endorsers=ENDORSE_REC)
    assert e.value.code == "BAD_COUNTER"
    with pytest.raises(LedgerReject) as e:
        led.record_decision(_fresh(world, hCtx="0" * 64), tx_ts_ms=T0 + 1200, endorsers=ENDORSE_REC)
    assert e.value.code == "BAD_HCTX"


def test_ledger_endorsement_and_msp_policies(world):
    led = world["ledger"]
    with pytest.raises(LedgerReject) as e:
        led.record_decision(world["rec2"], tx_ts_ms=T0 + 1200, endorsers={"Org1MSP"})
    assert e.value.code == "ENDORSEMENT"
    with pytest.raises(LedgerReject) as e:
        led.register_explainer_config(dict(world["cfg"], M=7), creator_msp="Org1MSP")
    assert e.value.code == "MSP"
    m = _model(seed=3)
    tid = world["cas"].put_tagged("theta", m.theta_obj())
    entry = ebar.model_registry_entry(tid, rnd=5, agg_id="fedavg", update_digests=["b" * 64], anomaly_scores=[0.0], prev_model_id=None)
    with pytest.raises(LedgerReject) as e:
        led.register_model(entry, endorsers={"Org1MSP"})
    assert e.value.code == "ENDORSEMENT"


def test_ledger_rejects_expired_config_and_hbg_mismatch(world):
    led = world["ledger"]
    with pytest.raises(LedgerReject) as e:
        led.record_decision(world["rec2"], tx_ts_ms=T0 + 10**9 + 1, endorsers=ENDORSE_REC)
    assert e.value.code in ("CFG_EXPIRED", "TS_SKEW")
    with pytest.raises(LedgerReject) as e:
        led.record_decision(_fresh(world, hBg="0" * 64), tx_ts_ms=T0 + 1200, endorsers=ENDORSE_REC)
    assert e.value.code == "HBG_MISMATCH"

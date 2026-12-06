"""P06.1 acceptance: each explanation-shopping attack, on a toy model with a planted top feature, measurably
changes the ranking under v1 and is rejected or neutralised under v2 (EBAR + mock ledger v2 + RAP)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit import ebar, shopping as sh  # noqa: E402
from audit.canon import canon_array, htag  # noqa: E402
from audit.cas import CAS  # noqa: E402
from audit.model_io import ScoringModel  # noqa: E402
from audit.rap import replay  # noqa: E402
from chain.mock_ledger_v2 import LedgerReject, MockLedgerV2  # noqa: E402

D = 6
T0 = 1_780_000_000_000


def _linear(w, b=0.0):
    return ScoringModel([np.asarray(w, float).reshape(-1, 1)], [np.array([b])], mean=np.zeros(len(w)), std=np.ones(len(w)))


TOY = _linear([2.0, 1.6, 1.5, 0.4, 0.2, 0.1])        # feature 0 is the planted top feature
ALT = _linear([0.1, 1.6, 1.5, 0.4, 0.2, 0.1])        # "another registered-looking model" that ignores feature 0


@pytest.fixture(scope="module")
def setup():
    rng = np.random.Generator(np.random.PCG64(0))
    pool = rng.normal(size=(300, D))
    x = np.array([2.0, 1.2, 1.2, 0.5, -0.3, 0.2])
    bg = pool[:8]
    ref = sh.reference_phi(TOY, x, pool[:200], seed=1, npermutations=6)
    j = int(np.argmax(np.abs(ref)))
    honest = sh.explain_det(TOY, x, bg, M=10, seed=7)
    return dict(rng=rng, pool=pool, x=x, bg=bg, ref=ref, j=j, honest=honest)


def test_reference_identifies_planted_feature(setup):
    assert setup["j"] == 0
    assert sh.rank_of(setup["honest"], 0) == 1


def test_rank_and_kendall_helpers():
    phi = np.array([0.1, -0.9, 0.5, 0.0])
    assert sh.rank_of(phi, 1) == 1 and sh.rank_of(phi, 0) == 3
    assert sh.kendall_dist(phi, phi) == pytest.approx(0.0)
    assert sh.kendall_dist(phi, -phi) == pytest.approx(0.0)          # ranks use |phi|
    assert sh.kendall_dist(np.array([3.0, 2, 1]), np.array([1.0, 2, 3])) == pytest.approx(1.0)


def _better(res, honest, s):
    return sh.objective(res.phi, s["j"], s["ref"]) > sh.objective(honest, s["j"], s["ref"])


def test_s1_background_cherry_picking_changes_ranking_under_v1(setup):
    s = setup
    res = sh.s1_background(TOY, s["x"], s["bg"], s["pool"], M=10, seed=7, j=s["j"], ref=s["ref"], budget=60,
                           rng=np.random.Generator(np.random.PCG64(3)))
    assert res.evals <= 60 and _better(res, s["honest"], s)
    assert res.rank >= 3  # planted feature pushed from rank 1 to >= 3 (of 6) by choosing x0-like background rows


def test_s2_seed_and_m_shopping_changes_ranking_under_v1(setup):
    s = setup
    res = sh.s2_seed(TOY, s["x"], s["bg"], j=s["j"], ref=s["ref"], budget=60, rng=np.random.Generator(np.random.PCG64(4)), Ms=(2, 3))
    assert res.evals <= 60 and _better(res, s["honest"], s)


def test_s3_model_swap_changes_ranking_under_v1(setup):
    s = setup
    res = sh.s3_model([ALT], s["x"], s["bg"], M=10, seed=7, j=s["j"], ref=s["ref"])
    assert res.rank > 3 and _better(res, s["honest"], s)


def test_s4_explainer_swap_changes_ranking_under_v1(setup):
    s = setup
    res = sh.s4_explainer(TOY, s["x"], s["bg"], M=10, seed=7, j=s["j"], ref=s["ref"], rng=np.random.Generator(np.random.PCG64(5)))
    assert res.evals >= 3 and _better(res, s["honest"], s)


# ---------------- v2: neutralised or rejected ----------------
@pytest.fixture()
def ledger_world(setup, tmp_path):
    cas, led = CAS(tmp_path / "cas"), MockLedgerV2()
    tid = cas.put_tagged("theta", TOY.theta_obj())
    cfg = ebar.explainer_config(M=10, h_bg=cas.put_tagged("bg", canon_array(setup["bg"])), lib_hash="0" * 64,
                                valid_from_ms=T0 - 10**6, valid_to_ms=T0 + 10**8)
    cid = led.register_explainer_config(cfg, "Org2MSP")
    led.register_model(ebar.model_registry_entry(tid, 1, "fedavg", ["a" * 64], [0.0], None), {"Org1MSP", "Org2MSP"})
    rec = ebar.build_record(cas, uav_id="u1", ctr=1, ts_client_ms=T0, window=setup["x"], model=TOY, model_id=tid, rnd=1,
                            agg_id="fedavg", cfg=cfg, cfg_id=cid, bg=setup["bg"])
    return dict(cas=cas, led=led, tid=tid, cfg=cfg, cid=cid, rec=rec)


def test_v2_residual_with_one_approved_config_equals_honest(setup, ledger_world):
    w = ledger_world
    approved = [(w["cfg"], w["cid"], setup["bg"])]
    res = sh.v2_residual(TOY, setup["x"], approved, "u1", 1, setup["j"], setup["ref"])
    honest = ebar.explain(TOY, ebar.dequantise(canon_array(setup["x"])), ebar.dequantise(canon_array(setup["bg"])), w["cfg"],
                          ebar.derive_seed(w["cid"], "u1", 1))
    assert np.array_equal(res.phi, honest) and res.evals == 1


@pytest.mark.parametrize("attack", ["s1", "s2", "s4"])
def test_v2_shopped_phi_is_accepted_by_ledger_but_rejected_by_rap(setup, ledger_world, attack):
    s, w = setup, ledger_world
    g = np.random.Generator(np.random.PCG64(9))
    shopped = {"s1": lambda: sh.s1_background(TOY, s["x"], s["bg"], s["pool"], M=10, seed=7, j=s["j"], ref=s["ref"], budget=40, rng=g),
               "s2": lambda: sh.s2_seed(TOY, s["x"], s["bg"], j=s["j"], ref=s["ref"], budget=40, rng=g, Ms=(2, 3)),
               "s4": lambda: sh.s4_explainer(TOY, s["x"], s["bg"], M=10, seed=7, j=s["j"], ref=s["ref"], rng=g)}[attack]()
    forged = sh.commit_shopped(w["cas"], w["rec"], shopped.phi)  # operator commits the shopped phi under the registered cfg
    w["led"].record_decision(forged, tx_ts_ms=T0 + 100, endorsers={"Org1MSP", "Org2MSP"})  # chaincode cannot see phi
    v = replay(forged, w["led"].view(), w["cas"])
    assert not v.accept and v.kind == "NONDETERMINISM" and v.field == "hPhi"


def test_v2_model_swap_is_rejected_by_registry(setup, ledger_world):
    w = ledger_world
    alt_id = w["cas"].put_tagged("theta", ALT.theta_obj())
    rec = ebar.build_record(w["cas"], uav_id="u1", ctr=1, ts_client_ms=T0, window=setup["x"], model=ALT, model_id=alt_id, rnd=1,
                            agg_id="fedavg", cfg=w["cfg"], cfg_id=w["cid"], bg=setup["bg"])
    with pytest.raises(LedgerReject) as e:
        w["led"].record_decision(rec, tx_ts_ms=T0 + 100, endorsers={"Org1MSP", "Org2MSP"})
    assert e.value.code == "UNREGISTERED_MODEL"
    # keeping p from the real model while committing phi from ALT breaks recomputation
    forged = sh.commit_shopped(w["cas"], w["rec"], sh.explain_det(ALT, setup["x"], setup["bg"], M=10, seed=7))
    assert replay(forged, w["led"].view(), w["cas"]).kind == "NONDETERMINISM"

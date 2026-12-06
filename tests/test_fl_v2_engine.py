"""P07 tests: FL engine v2 on a tiny synthetic federation; DP helpers; randomized Krum."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl import fl_v2  # noqa: E402
from experiments.v2.fl_data import FLData  # noqa: E402
from privacy.dpfedavg import epsilon, sensitivity, sigma_for  # noqa: E402
from privacy.krum_identity import randomized_krum  # noqa: E402


def tiny(K=7, n=120, d=6, seed=0):
    rng = np.random.Generator(np.random.PCG64(seed))
    w = rng.normal(size=d)
    def make(m):
        X = rng.normal(size=(m, d))
        return X, (X @ w > 0).astype(int)
    clients = [make(n) for _ in range(K)]
    Xt, yt = make(300)
    meta = pd.DataFrame({"flight_id": np.repeat(np.arange(30), 10), "t_start": np.tile(np.arange(10.0), 30),
                         "label": yt, "cls": np.where(yt == 1, "attack", "normal"), "onset": np.nan})
    return FLData("tiny", clients, Xt, yt, meta, [f"x{i}" for i in range(d)], ttd=False)


CFG = dict(K=7, rounds=4, local_epochs=1, batch=32, max_rows=100)


def test_clean_fedavg_learns_and_is_deterministic():
    d = tiny()
    a = fl_v2.run(d, dict(CFG, aggregator="fedavg"), seed=1)
    b = fl_v2.run(d, dict(CFG, aggregator="fedavg"), seed=1)
    assert a["status"] == "ok" and a["metrics"]["f1"] > 0.8
    assert a["metrics"] == b["metrics"]


@pytest.mark.parametrize("attack", ["label_flip", "scale", "alie", "ipm_0.1", "ipm_10", "minmax", "minsum"])
def test_every_attack_runs_under_trimmed_mean(attack):
    r = fl_v2.run(tiny(), dict(CFG, aggregator="trimmed_mean", attack=attack, f=1), seed=0)
    assert r["status"] in ("ok", "diverged") and all(len(b) == 1 for b in r["trace"]["byz"])


def test_rotating_set_changes_between_rounds_static_does_not():
    d = tiny()
    st = fl_v2.run(d, dict(CFG, aggregator="median", attack="alie", f=2, set="static"), seed=3)
    ro = fl_v2.run(d, dict(CFG, aggregator="median", attack="alie", f=2, set="rotating"), seed=3)
    assert len({tuple(b) for b in st["trace"]["byz"]}) == 1
    assert len({tuple(b) for b in ro["trace"]["byz"]}) > 1


def test_invalid_aggregator_is_not_run():
    r = fl_v2.run(tiny(), dict(CFG, aggregator="bulyan", attack="alie", f=2), seed=0)
    assert r["status"] == "invalid"


def test_repgate_registers_one_model_per_round():
    r = fl_v2.run(tiny(), dict(CFG, aggregator="repgate", attack="scale", f=1), seed=0)
    assert r["status"] == "ok" and r["ledger_models"] == CFG["rounds"]


def test_central_and_gbt_modes():
    d = tiny()
    assert fl_v2.run(d, dict(CFG, mode="central"), seed=0)["metrics"]["f1"] > 0.8
    assert fl_v2.run(d, dict(CFG, mode="central", model="gbt"), seed=0)["status"] == "ok"


def test_dp_sensitivities_and_accountant_monotone():
    assert sensitivity("fedavg", 15, 3, 1.0) == pytest.approx(2 / 15)
    assert sensitivity("trimmed_mean", 15, 3, 1.0) == pytest.approx(2 / 9)
    assert sensitivity("krum", 15, 3, 1.0) == 2.0
    assert epsilon(2.0, 25, 1e-5) > epsilon(4.0, 25, 1e-5)
    s = sigma_for(4.0, 25, 1 / 150)
    assert epsilon(s, 25, 1 / 150) <= 4.0 + 1e-9 and epsilon(s * 0.99, 25, 1 / 150) > 4.0


def test_dp_run_and_randomized_krum():
    d = tiny()
    r = fl_v2.run(d, dict(CFG, aggregator="fedavg", dp_clip=1.0, dp_sigma=1.0), seed=0)
    assert r["status"] == "ok"
    U = np.vstack([np.zeros((6, 3)), np.full((1, 3), 9.0)])
    rng = np.random.Generator(np.random.PCG64(0))
    picks = {randomized_krum(U + np.arange(7)[:, None] * 1e-3, 1, 3, rng).selected[0] for _ in range(50)}
    assert picks <= set(range(6)) and len(picks) == 3


def test_force_runs_past_validity_and_flags_it():
    from fl import aggregators_v2 as A
    U = np.arange(5.0).reshape(-1, 1)
    assert not A.krum(U, 2).valid and A.krum(U, 2, force=True).valid
    assert not A.bulyan(np.zeros((8, 2)), 2, force=True).valid       # beta = 8 - 8 = 0
    r = fl_v2.run(tiny(), dict(CFG, aggregator="krum", attack="alie", f=3, allow_invalid=True), seed=0)
    assert r["status"] == "ok" and r["valid_regime"] is False


def test_cohort_subset_and_dp_eps():
    r = fl_v2.run(tiny(), dict(CFG, K=5, aggregator="fedavg", dp_eps=4.0, dp_delta=0.01, dp_clip=1.0,
                               record_norms=True), seed=0)
    assert r["status"] == "ok" and len(r["trace"]["update_norms"][0]) == 5 and r["dp_sigma"] > 0

"""Exploratory additions after CP5 (X1 IID-partition control, X3 Rep-Gated sensitivity): engine options are
additive, default to the pre-registered behaviour, and are deterministic."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl import fl_v2  # noqa: E402
from test_fl_v2_engine import CFG, tiny  # noqa: E402


def test_defaults_unchanged_by_new_keys():
    d = tiny()
    a = fl_v2.run(d, dict(CFG, aggregator="fedavg"), seed=3)
    b = fl_v2.run(d, dict(CFG, aggregator="fedavg", partition=None, rg_rho=None), seed=3)
    assert a["metrics"] == b["metrics"]


def test_iid_partition_keeps_rows_and_client_count(monkeypatch):
    d = tiny()
    seen = {}
    orig = np.array_split

    def spy(a, n):
        seen["n"], seen["len"] = n, len(a)
        return orig(a, n)
    monkeypatch.setattr(fl_v2.np, "array_split", spy)
    r = fl_v2.run(d, dict(CFG, aggregator="fedavg", partition="iid"), seed=0)
    assert r["status"] == "ok"
    assert seen == {"n": len(d.clients), "len": sum(min(len(y), CFG["max_rows"]) for _, y in d.clients)}


def test_iid_partition_is_deterministic_and_differs_from_default():
    d = tiny()
    a = fl_v2.run(d, dict(CFG, aggregator="fedavg", partition="iid"), seed=1)
    b = fl_v2.run(d, dict(CFG, aggregator="fedavg", partition="iid"), seed=1)
    c = fl_v2.run(d, dict(CFG, aggregator="fedavg"), seed=1)
    assert a["metrics"] == b["metrics"]
    assert a["metrics"] != c["metrics"]


def test_unknown_partition_rejected():
    with pytest.raises(ValueError):
        fl_v2.run(tiny(), dict(CFG, partition="dirichlet"), seed=0)


def test_rg_params_reach_repgate():
    d = tiny()
    base = dict(CFG, rounds=8, aggregator="repgate", attack="scale", f=2)
    strict = fl_v2.run(d, dict(base, rg_k_mad=0.0, rg_patience=1), seed=0)
    lax = fl_v2.run(d, dict(base, rg_k_mad=1e9), seed=0)
    n_strict = sum(len(x or []) for x in strict["trace"]["excluded"])
    n_lax = sum(len(x or []) for x in lax["trace"]["excluded"])
    assert n_lax == 0 and n_strict > 0


def test_rg_params_rejected_for_other_aggregators():
    with pytest.raises(ValueError):
        fl_v2.run(tiny(), dict(CFG, aggregator="fedavg", rg_k_mad=2.0), seed=0)

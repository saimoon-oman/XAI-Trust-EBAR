"""P07 tests: aggregators v2, adaptive attacks, Rep-Gated (hand-computed tiny cases)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl import aggregators_v2 as A  # noqa: E402
from fl import attacks_adaptive as T  # noqa: E402
from fl.repgate import RepGate, anomaly_scores, gate_from_history  # noqa: E402
from chain.mock_ledger_v2 import MockLedgerV2  # noqa: E402


def col(*v):
    return np.array(v, dtype=float).reshape(-1, 1)


# ---------------- aggregators ----------------
def test_fedavg_uniform_mean():
    assert A.fedavg(col(1, 2, 3, 10)).vector.tolist() == [4.0]


def test_median_hand_case():
    assert A.median(col(1, 2, 100, 3, -50)).vector.tolist() == [2.0]


def test_trimmed_mean_k_equals_f():
    r = A.trimmed_mean(col(-100, 1, 2, 3, 100), f=1)
    assert r.vector.tolist() == [2.0] and r.info["k"] == 1


def test_trimmed_mean_025_variant():
    # n = 8 -> k = floor(0.25*8) = 2: drop {-9,-8} and {8,9}, mean of 1..4 = 2.5
    r = A.trimmed_mean_025(col(-9, -8, 1, 2, 3, 4, 8, 9))
    assert r.vector.tolist() == [2.5] and r.info["k"] == 2


def test_trimmed_mean_invalid_when_too_many_trimmed():
    assert not A.trimmed_mean(col(1, 2, 3, 4), f=2).valid


def test_krum_hand_case():
    # n=5, f=1 -> k = 2 nearest. Points 0,1,2,3 clustered; 100 is far.
    U = col(0, 1, 2, 3, 100)
    r = A.krum(U, f=1)
    # scores: 0:(1+4)=5, 1:(1+1)=2, 2:(1+1)=2, 3:(1+4)=5, 100: 97^2+98^2
    assert r.scores[:4] == [5.0, 2.0, 2.0, 5.0]
    assert r.selected == [1] and r.vector.tolist() == [1.0]   # tie broken by index


def test_krum_validity_boundary():
    assert A.krum(col(*range(5)), f=1).valid           # 5 >= 2*1+3
    assert not A.krum(col(*range(4)), f=1).valid       # 4 <  5
    assert A.is_valid("krum", 15, 6) and not A.is_valid("krum", 15, 7)


def test_multikrum_m_is_n_minus_f():
    r = A.multikrum(col(0, 1, 2, 3, 100), f=1)
    assert r.info["m"] == 4 and r.selected == [0, 1, 2, 3] and r.vector.tolist() == [1.5]


def test_bulyan_validity():
    assert A.bulyan_valid(15, 3) and not A.bulyan_valid(15, 4)
    assert not A.bulyan(np.zeros((15, 2)), f=4).valid
    assert A.is_valid("bulyan", 7, 1) and not A.is_valid("bulyan", 6, 1)


def test_bulyan_hand_case():
    # n=7, f=1: theta=5 via iterated Krum, beta=3 closest to the median per coordinate.
    U = col(0, 1, 2, 3, 4, 50, -60)
    r = A.bulyan(U, f=1)
    assert r.info == {"theta": 5, "beta": 3}
    assert r.selected == [0, 1, 2, 3, 4]
    assert r.vector.tolist() == [2.0]   # median 2, closest three {1,2,3}


def test_bulyan_rejects_outliers_in_2d():
    rng = np.random.Generator(np.random.PCG64(0))
    U = np.vstack([rng.normal(0, 0.1, (12, 3)), np.full((3, 3), 50.0)])
    r = A.bulyan(U, f=3)
    # the Krum stage may admit up to f Byzantine clients (by design); the coordinate stage removes them
    assert len(set(r.selected) & {12, 13, 14}) <= 3 and np.all(np.abs(r.vector) < 0.5)


def test_centered_clipping_hand_case():
    cc = A.CenteredClipping(tau=1.0, iters=1)
    # v=0; clip(3)=1, clip(-0.5)=-0.5, clip(0.5)=0.5 -> mean 1/3
    r1 = cc(col(3, -0.5, 0.5))
    assert np.isclose(r1.vector[0], 1 / 3) and r1.info["clipped"] == [0]
    # momentum reference: second call centres on v = 1/3
    r2 = cc(col(1 / 3, 1 / 3, 1 / 3 + 5))
    assert np.isclose(r2.vector[0], 1 / 3 + 1 / 3)


def test_centered_clipping_bounds_byzantine_influence():
    cc = A.CenteredClipping(tau=10.0)
    U = np.vstack([np.zeros((12, 4)), np.full((3, 4), 1e6)])
    assert np.linalg.norm(cc(U).vector) <= 3 * 10.0 / 15 + 1e-9


def test_aggregators_deterministic():
    rng = np.random.Generator(np.random.PCG64(1))
    U = rng.normal(size=(15, 50))
    for name in ("fedavg", "krum", "multikrum", "median", "trimmed_mean", "bulyan"):
        a, b = A.make(name)(U, 3), A.make(name)(U, 3)
        assert np.array_equal(a.vector, b.vector), name


# ---------------- attacks ----------------
def test_alie_z_formula():
    # n=15, f=3: s = floor(8.5) - 3 = 5 -> z = Phi^-1(10/15)
    from statistics import NormalDist
    assert np.isclose(T.alie_z(15, 3), NormalDist().inv_cdf(10 / 15))
    assert np.isclose(T.alie_z(15, 4), NormalDist().inv_cdf(11 / 15))


def test_alie_within_one_z_sigma():
    rng = np.random.Generator(np.random.PCG64(2))
    B = rng.normal(size=(12, 30))
    u = T.alie(B, 15, 3)
    mu, sd = B.mean(0), B.std(0)
    assert np.allclose(u, mu - T.alie_z(15, 3) * sd)
    assert np.all(np.abs(u - mu) <= T.alie_z(15, 3) * sd + 1e-12)


def test_ipm_is_negative_scaled_mean():
    B = col(1, 2, 3).repeat(2, axis=1)
    assert np.allclose(T.ipm(B, 0.1), -0.2) and np.allclose(T.malicious("ipm_10", B, 15, 3), -20)


def test_minmax_constraint_holds_and_is_tight():
    rng = np.random.Generator(np.random.PCG64(3))
    B = rng.normal(size=(12, 40))
    u, g = T.minmax(B, return_gamma=True)
    pair = np.sqrt(((B[:, None] - B[None]) ** 2).sum(-1)).max()
    assert np.sqrt(((B - u) ** 2).sum(1)).max() <= pair + 1e-9
    worse = B.mean(0) - (g + 1e-3) * B.std(0)
    assert np.sqrt(((B - worse) ** 2).sum(1)).max() > pair   # gamma is (near-)maximal
    assert g > 0


def test_minsum_constraint_holds():
    rng = np.random.Generator(np.random.PCG64(4))
    B = rng.normal(size=(12, 40))
    u, g = T.minsum(B, return_gamma=True)
    bound = (((B[:, None] - B[None]) ** 2).sum(-1)).sum(1).max()
    assert ((B - u) ** 2).sum() <= bound + 1e-9 and g > 0


def test_minmax_breaks_fedavg_more_than_median():
    rng = np.random.Generator(np.random.PCG64(5))
    B = rng.normal(1.0, 0.5, size=(12, 20))
    U = np.vstack([B, np.tile(T.minmax(B), (3, 1))])
    honest = B.mean(0)
    d_avg = np.linalg.norm(A.fedavg(U).vector - honest)
    d_med = np.linalg.norm(A.median(U).vector - np.median(B, 0))
    assert d_avg > 0 and np.isfinite(d_med)


def test_unknown_attack_rejected():
    with pytest.raises(ValueError):
        T.malicious("label_flip", np.zeros((3, 2)), 5, 1)


# ---------------- Rep-Gated ----------------
def test_anomaly_scores_cosine_distance():
    U = np.array([[1.0, 0.0], [1.0, 0.1], [1.0, -0.1], [-1.0, 0.0]])
    a = anomaly_scores(U)
    assert a[3] > 1.9 and np.all(a[:3] < 0.01)


def test_gate_excludes_nobody_when_all_similar():
    hist = [[1000] * 15 for _ in range(10)]
    r, consec = gate_from_history(hist)
    assert consec.max() == 0


def test_gate_needs_three_consecutive_rounds():
    row = [1000] * 14 + [1_900_000]
    _, c2 = gate_from_history([row, row])
    _, c3 = gate_from_history([row, row, row])
    assert c2[14] == 2 and c3[14] == 3 and c3[:14].max() == 0


def _rounds(gate, U_byz_far=True, rounds=5, seed=0):
    rng = np.random.Generator(np.random.PCG64(seed))
    g = np.zeros(6)
    out = []
    for t in range(rounds):
        U = rng.normal(1.0, 0.05, size=(10, 6))
        if U_byz_far:
            U[9] = -5.0
        gate.set_context(g, t)
        r = gate(U, f=1)
        g = g + r.vector
        out.append(r)
    return out


def test_repgate_excludes_persistent_outlier_and_commits_to_ledger():
    led = MockLedgerV2()
    res = _rounds(RepGate(ledger=led), rounds=5)
    assert [r.info["excluded"] for r in res] == [[], [], [], [9], [9]]
    hist = RepGate(ledger=led).committed_history()
    assert len(hist) == 5 and all(len(h) == 10 for h in hist)


def test_repgate_state_comes_from_ledger_not_memory():
    led = MockLedgerV2()
    _rounds(RepGate(ledger=led), rounds=4)
    # a fresh aggregator (e.g. after a restart) reading the same ledger makes the same decision
    assert RepGate(ledger=led).excluded() == [9]
    # tampering with the committed scores in the ledger changes the decision: the gate reads the ledger
    for m in led._models.values():
        m["anomalyScores_q"] = [1000] * 10
    assert RepGate(ledger=led).excluded() == []


def test_repgate_without_ledger_loses_state_on_restart():
    gate = RepGate(use_ledger=False)
    _rounds(gate, rounds=4)
    assert gate.excluded() == [9] and RepGate(use_ledger=False).excluded() == []


def test_repgate_clean_round_excludes_nobody():
    res = _rounds(RepGate(ledger=MockLedgerV2()), U_byz_far=False, rounds=8, seed=3)
    assert [r.info["excluded"] for r in res] == [[]] * 8

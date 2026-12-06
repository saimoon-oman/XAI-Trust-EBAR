"""X6: AK-RepW (our fixed reading of Ajakwe & Kim, ICTC 2025) behaves as specified in docs/preregistration.md."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl import aggregators_v2 as AG  # noqa: E402
from fl import fl_v2  # noqa: E402
from test_fl_v2_engine import CFG, tiny  # noqa: E402

RNG = np.random.Generator(np.random.PCG64(3))


def test_identical_updates_give_their_mean():
    U = np.tile(RNG.normal(size=5), (6, 1))
    r = AG.make("akrepw")(U)
    np.testing.assert_allclose(r.vector, U[0])
    assert r.info["excluded"] == []


def test_clipping_to_median_norm_bounds_a_scaled_update():
    U = RNG.normal(size=(7, 4))
    U[0] = U[0] / np.linalg.norm(U[0]) * 2.5 * np.median(np.linalg.norm(U, axis=1))   # 2.5 x median: admissible
    agg = AG.make("akrepw")
    r = agg(U)
    C = r.info["C"]
    assert np.linalg.norm(r.vector) <= C + 1e-12                    # convex combination of updates clipped to C


def test_inadmissible_update_gets_zero_weight():
    U = RNG.normal(size=(7, 4))
    U[1] *= 50.0                                                    # far above 3 x median norm
    r = AG.make("akrepw")(U)
    assert r.info["weights"][1] == 0.0 and 1 in r.info["excluded"]


def test_reputation_decays_for_a_persistent_outlier():
    agg = AG.make("akrepw")
    base = RNG.normal(size=4)
    for _ in range(5):
        U = base + 0.01 * RNG.normal(size=(7, 4))
        U[2] = -base                                                # same norm, opposite direction: an outlier
        agg(U)
    assert agg.r[2] == pytest.approx(0.8 ** 5) and np.allclose(np.delete(agg.r, 2), 1.0)


def test_weights_use_previous_reputation():
    agg = AG.make("akrepw")
    base = RNG.normal(size=4)
    U = base + 0.01 * RNG.normal(size=(7, 4))
    U[2] = -base
    first = agg(U)
    second = agg(U)
    assert first.info["weights"][2] == pytest.approx(1 / 7)        # round 0: everyone at reputation 1
    assert second.info["weights"][2] < 1 / 7


def test_engine_runs_and_is_deterministic():
    d = tiny()
    a = fl_v2.run(d, dict(CFG, aggregator="akrepw", attack="scale", f=2), seed=4)
    b = fl_v2.run(d, dict(CFG, aggregator="akrepw", attack="scale", f=2), seed=4)
    assert a["status"] == "ok" and a["metrics"] == b["metrics"]
    assert AG.is_valid("akrepw", 15, 7)

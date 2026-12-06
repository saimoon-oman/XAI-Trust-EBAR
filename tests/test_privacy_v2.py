"""P10 tests: RDP accountant against published reference values; randomized-Krum identity-leak trace.

References
- Bun & Steinke (2016), Prop. 1.3 / Lemma 3.5: T Gaussian mechanisms with noise multiplier sigma are rho-zCDP with
  rho = T / (2 sigma^2), which gives (rho + 2 sqrt(rho ln(1/delta)), delta)-DP. This closed form is exactly the minimum
  over continuous alpha of Mironov's (2017, Prop. 3) conversion alpha*rho + ln(1/delta)/(alpha-1), attained at
  alpha* = 1 + sqrt(ln(1/delta)/rho). Our accountant minimises over a grid, so it must match to grid precision.
- Balle & Wang (2018), Thm. 8 (= Dong, Roth & Su 2022, Cor. 2.13): the exact privacy curve of the Gaussian mechanism
  with mu = sqrt(T)/sigma is delta(eps) = Phi(-eps/mu + mu/2) - e^eps Phi(-eps/mu - mu/2). Any valid accountant's eps
  must be >= the exact eps; RDP is known to be loose by a modest factor.
- Dwork & Roth (2014), Thm. A.1: sigma = sqrt(2 ln(1.25/delta))/eps gives (eps, delta)-DP for eps < 1 (sanity check of
  the exact curve used above).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl import fl_v2  # noqa: E402
from privacy.dpfedavg import epsilon, sigma_for  # noqa: E402
from test_fl_v2_engine import CFG, tiny  # noqa: E402


def exact_delta(eps, mu):
    return norm.cdf(-eps / mu + mu / 2) - math.exp(eps) * norm.cdf(-eps / mu - mu / 2)


def exact_eps(sigma, T, delta):
    mu = math.sqrt(T) / sigma
    return brentq(lambda e: exact_delta(e, mu) - delta, 0.0, 500.0)


# (sigma, T, delta, Bun-Steinke eps computed by hand: rho + 2 sqrt(rho ln(1/delta)))
REF = [
    (1.0, 1, 1e-5, 0.5 + 2 * math.sqrt(0.5 * math.log(1e5))),          # 5.298526
    (10.0, 25, 1 / 150, 0.125 + 2 * math.sqrt(0.125 * math.log(150))),  # 1.707820
    (2.0, 100, 1e-5, 12.5 + 2 * math.sqrt(12.5 * math.log(1e5))),       # 36.4904
]


def test_reference_values_are_what_the_comment_says():
    assert REF[0][3] == pytest.approx(5.298526, abs=1e-6)
    assert REF[1][3] == pytest.approx(1.707820, abs=1e-6)


@pytest.mark.parametrize("sigma,T,delta,ref", REF)
def test_accountant_matches_bun_steinke_closed_form(sigma, T, delta, ref):
    e = epsilon(sigma, T, delta)
    assert e >= ref - 1e-9                       # a grid minimum can never beat the continuous minimum
    assert e == pytest.approx(ref, rel=1e-4)


@pytest.mark.parametrize("sigma,T,delta", [(1.0, 1, 1e-5), (10.0, 25, 1 / 150), (5.0, 25, 1 / 150), (2.0, 100, 1e-5)])
def test_accountant_upper_bounds_the_exact_gaussian_curve(sigma, T, delta):
    ex, e = exact_eps(sigma, T, delta), epsilon(sigma, T, delta)
    assert ex <= e <= 2.0 * ex


def test_exact_curve_agrees_with_classical_gaussian_mechanism():
    eps, delta = 0.5, 1e-5
    sigma = math.sqrt(2 * math.log(1.25 / delta)) / eps
    assert exact_eps(sigma, 1, delta) <= eps


@pytest.mark.parametrize("eps", [8.0, 4.0, 2.0, 1.0])
def test_sigma_for_hits_the_target(eps):
    s = sigma_for(eps, 25, 1 / 150)
    assert epsilon(s, 25, 1 / 150) <= eps
    assert epsilon(s * (1 - 1e-6), 25, 1 / 150) > eps - 1e-6


@pytest.mark.parametrize("m", [1, 3])
def test_randomized_krum_identity_trace(m):
    r = fl_v2.run(tiny(), dict(CFG, aggregator="krum", f_hat=1, rkrum_m=m), seed=0)
    t = r["trace"]
    assert r["status"] == "ok"
    assert len(t["rk_candidates"]) == CFG["rounds"] and all(len(c) == m for c in t["rk_candidates"])
    assert all(s[0] in c for s, c in zip(t["selected"], t["rk_candidates"]))
    # without DP noise the released update is a copy of the selected one: a reader with all updates always wins
    assert all(t["rk_cos_match"])


def test_identity_trace_does_not_change_the_model():
    """The trace is computed after aggregation and consumes no randomness: metrics are reproducible."""
    a = fl_v2.run(tiny(), dict(CFG, aggregator="krum", f_hat=1, rkrum_m=3), seed=2)
    b = fl_v2.run(tiny(), dict(CFG, aggregator="krum", f_hat=1, rkrum_m=3), seed=2)
    assert a["metrics"] == b["metrics"] and a["trace"]["selected"] == b["trace"]["selected"]

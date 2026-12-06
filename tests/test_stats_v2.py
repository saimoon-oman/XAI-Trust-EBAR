"""P11.1: statistics helpers against scipy / statsmodels reference outputs."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as ss
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stats.bootstrap import ci  # noqa: E402
from stats.tests import holm, paired_wilcoxon, rank_biserial  # noqa: E402
from stats.tost import tost_paired  # noqa: E402

RNG = np.random.Generator(np.random.PCG64(7))
A = RNG.normal(0.46, 0.02, 10)
B = A - RNG.normal(0.03, 0.01, 10)


def test_holm_matches_statsmodels():
    p = np.array([0.001, 0.04, 0.03, 0.2, 0.0195, 0.5, 0.002])
    adj, rej = holm(p)
    r_sm, p_sm, _, _ = multipletests(p, alpha=0.05, method="holm")
    np.testing.assert_allclose(adj, p_sm)
    assert (rej == r_sm).all()


def test_wilcoxon_matches_scipy():
    out = paired_wilcoxon(A, B)
    ref = ss.wilcoxon(A, B, method="auto", zero_method="wilcox")
    assert out["p"] == pytest.approx(ref.pvalue) and out["stat"] == pytest.approx(ref.statistic)


def test_smallest_exact_p_with_ten_seeds():
    """The pre-registration's multiplicity argument: all 10 differences positive -> p = 2 / 2**10."""
    out = paired_wilcoxon(np.arange(10) + 1.0, np.zeros(10))
    assert out["p"] == pytest.approx(2 / 1024) and out["r"] == 1.0


def test_rank_biserial_reference_values():
    # differences 1, -2, 3, 4 -> ranks 1, 2, 3, 4; W+ = 8, W- = 2 -> r = 0.6
    assert rank_biserial([1, 0, 3, 4], [0, 2, 0, 0]) == pytest.approx(0.6)
    assert rank_biserial([0, 0, 0], [1, 2, 3]) == -1.0
    assert rank_biserial([1, 2], [1, 2]) == 0.0


def test_all_ties_is_not_significant():
    assert paired_wilcoxon([0.5] * 10, [0.5] * 10)["p"] == 1.0


def test_tost_matches_two_one_sided_t_tests():
    a2 = RNG.normal(0.46, 0.02, 10)
    b2 = a2 - 0.004 - RNG.normal(0, 0.003, 10)
    o2 = tost_paired(a2, b2, delta=0.02)
    dd = a2 - b2
    p_lo = ss.ttest_1samp(dd, -0.02, alternative="greater").pvalue
    p_hi = ss.ttest_1samp(dd, 0.02, alternative="less").pvalue
    assert o2["p"] == pytest.approx(max(p_lo, p_hi)) and o2["equivalent"]


def test_tost_rejects_equivalence_for_large_gap():
    assert not tost_paired(A, B, delta=0.02)["equivalent"]   # mean gap ~0.03 > delta


def test_bootstrap_ci_brackets_mean_and_is_seeded():
    lo, hi = ci(A)
    assert lo < A.mean() < hi and ci(A) == (lo, hi)
    ref = ss.bootstrap((A,), np.mean, n_resamples=10_000, method="percentile",
                       rng=np.random.Generator(np.random.PCG64(0))).confidence_interval
    assert lo == pytest.approx(ref.low, abs=0.003) and hi == pytest.approx(ref.high, abs=0.003)

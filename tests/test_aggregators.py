import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl.aggregators import fedavg, krum, trimmed_mean


def _weights(*values):
    """Build a single-layer weight set filled with `values[i]` for client i."""
    return [[np.full((3, 2), v)] for v in values]


def test_fedavg_equal_weighting():
    client_weights = _weights(1.0, 3.0)
    result = fedavg(client_weights, client_sizes=[10, 10])
    assert np.allclose(result[0], 2.0)


def test_fedavg_sample_size_weighting():
    client_weights = _weights(0.0, 10.0)
    result = fedavg(client_weights, client_sizes=[90, 10])
    assert np.allclose(result[0], 1.0)  # 90% weight on the 0.0 client


def test_krum_selects_honest_cluster():
    # 5 clients: 4 honest clustered near 1.0, 1 Byzantine far away.
    rng = np.random.default_rng(0)
    honest = [[np.full((4,), 1.0) + rng.normal(0, 0.01, 4)] for _ in range(4)]
    byzantine = [[np.full((4,), 500.0)]]
    client_weights = honest + byzantine
    result = krum(client_weights, num_byzantine=1)
    assert np.allclose(result[0], 1.0, atol=0.1)


def test_krum_raises_when_cohort_too_small():
    client_weights = _weights(1.0, 2.0, 3.0)
    with pytest.raises(ValueError):
        krum(client_weights, num_byzantine=2)  # n - f - 2 = -1


def test_trimmed_mean_discards_outliers():
    # 5 values with one extreme outlier; trimming should remove it.
    client_weights = _weights(1.0, 2.0, 3.0, 4.0, 1000.0)
    result = trimmed_mean(client_weights, trim_ratio=0.2)
    # trim_k = floor(0.2*5) = 1, drops lowest 1.0 and highest 1000.0, keeps [2,3,4]
    assert np.allclose(result[0], 3.0)


def test_trimmed_mean_zero_ratio_equals_plain_mean():
    client_weights = _weights(1.0, 2.0, 3.0)
    result = trimmed_mean(client_weights, trim_ratio=0.0)
    assert np.allclose(result[0], 2.0)


def test_trimmed_mean_rejects_invalid_ratio():
    client_weights = _weights(1.0, 2.0)
    with pytest.raises(ValueError):
        trimmed_mean(client_weights, trim_ratio=0.5)

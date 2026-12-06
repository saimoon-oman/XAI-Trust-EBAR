"""95 % percentile bootstrap CI of the mean over seeds (pre-registration §4: 10,000 resamples, PCG64(0))."""
from __future__ import annotations

import numpy as np


def ci(values, n_resamples: int = 10_000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.Generator(np.random.PCG64(seed))
    means = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    a = (1 - level) / 2
    return (float(np.quantile(means, a)), float(np.quantile(means, 1 - a)))

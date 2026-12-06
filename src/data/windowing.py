"""1 s windows over the harmonised 10 Hz frame (P02.4).

Per channel: last, mean, std, min, max, delta (last - first) over the samples present in the
window, plus the mask fraction. If a channel has no sample in a window, its six statistics
are NaN and its mask fraction is 0. Nothing is imputed here; models handle NaN explicitly.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .schema import CHANNEL_NAMES, RATE_HZ

WIN = RATE_HZ          # 1 s = 10 samples
STRIDE = RATE_HZ       # stride 1 s
STATS = ("last", "mean", "std", "min", "max", "delta")


def feature_names(channels: Sequence[str] = CHANNEL_NAMES) -> list[str]:
    return [f"{c}__{s}" for c in channels for s in STATS] + [f"{c}__mfrac" for c in channels]


def _window_stats(x: np.ndarray) -> np.ndarray:
    """x: (n_windows, WIN) with NaN for missing -> (n_windows, 6)."""
    present = ~np.isnan(x)
    any_ = present.any(axis=1)
    out = np.full((x.shape[0], len(STATS)), np.nan)
    if not any_.any():
        return out
    xs = x[any_]
    p = present[any_]
    last_idx = WIN - 1 - np.argmax(p[:, ::-1], axis=1)
    first_idx = np.argmax(p, axis=1)
    rows = np.arange(xs.shape[0])
    last, first = xs[rows, last_idx], xs[rows, first_idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[any_] = np.stack([last, np.nanmean(xs, 1), np.nanstd(xs, 1), np.nanmin(xs, 1), np.nanmax(xs, 1), last - first], axis=1)
    return out


def make_windows(frame: pd.DataFrame, flight_id: str, label_intervals_s: Sequence[tuple[float, float]] = (),
                 onset_s: float | None = None, channels: Sequence[str] = CHANNEL_NAMES) -> pd.DataFrame:
    """Cut a harmonised frame into windows.

    Label = 1 if any sample in the window lies inside an attack/fault interval. ``onset_s`` is a
    shorthand for the interval [onset_s, +inf). Intervals are in seconds relative to frame t_s.
    """
    intervals = list(label_intervals_s)
    if onset_s is not None:
        intervals.append((float(onset_s), float("inf")))
    n = len(frame) // WIN
    if n == 0:
        return pd.DataFrame(columns=["flight_id", "t_start", "t_end", "label", "onset"] + feature_names(channels))
    t = frame["t_s"].to_numpy()[: n * WIN].reshape(n, WIN)
    feats = []
    for c in channels:
        x = frame[c].to_numpy(dtype=np.float64)[: n * WIN].reshape(n, WIN)
        feats.append(_window_stats(x))
    mfrac = np.stack([frame[f"m_{c}"].to_numpy()[: n * WIN].reshape(n, WIN).mean(axis=1) for c in channels], axis=1)
    X = np.concatenate(feats + [mfrac], axis=1)
    label = np.zeros(n, dtype=np.int8)
    for a, b in intervals:
        label |= ((t >= a) & (t <= b)).any(axis=1).astype(np.int8)
    out = pd.DataFrame(X, columns=feature_names(channels))
    out.insert(0, "onset", np.nan if not intervals else min(a for a, _ in intervals))
    out.insert(0, "label", label)
    out.insert(0, "t_end", t[:, -1])
    out.insert(0, "t_start", t[:, 0])
    out.insert(0, "flight_id", flight_id)
    return out

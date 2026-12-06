"""Shared train/test and per-depot partitioning helpers used by the
Section 3.2 clean-condition comparison and the Section 5.2 FL sweeps.
Splitting is done at the flight level (not row level) since rows within
a flight are temporally correlated — row-level splitting would leak
within-flight signal across train/test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def flight_level_split(df: pd.DataFrame, test_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    flight_ids = df["flight_id"].unique()
    rng.shuffle(flight_ids)
    n_test = int(len(flight_ids) * test_frac)
    test_flights = set(flight_ids[:n_test])
    is_test = df["flight_id"].isin(test_flights)
    return df[~is_test], df[is_test]


def partition_by_depot(df: pd.DataFrame, feature_columns: list[str]):
    """Returns {depot_id: (X, y)} — the natural per-depot FL-client partition."""
    partitions = {}
    for depot_id, depot_df in df.groupby("depot_id"):
        X = depot_df[feature_columns].to_numpy(dtype=float)
        y = depot_df["label"].to_numpy(dtype=float)
        partitions[depot_id] = (X, y)
    return partitions

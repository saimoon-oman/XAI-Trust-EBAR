import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telemetry_gen import ATTACK_TYPES, FEATURE_COLUMNS, TelemetryGenerator


def _make_gen(**overrides):
    kwargs = dict(num_depots=4, flights_per_depot=6, samples_per_flight=50,
                  attack_flight_frac=0.6, seed=42)
    kwargs.update(overrides)
    return TelemetryGenerator(**kwargs)


def test_generate_shape_and_columns():
    gen = _make_gen()
    df = gen.generate()
    assert len(df) == 4 * 6 * 50
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert set(df["depot_id"].unique()) == set(range(4))
    assert df["flight_id"].nunique() == 4 * 6


def test_labels_are_binary_and_attack_types_valid():
    df = _make_gen().generate()
    assert set(df["label"].unique()) <= {0, 1}
    seen_types = set(df["attack_type"].unique())
    assert seen_types <= set(ATTACK_TYPES) | {"none"}


def test_benign_flights_have_all_zero_labels():
    df = _make_gen().generate()
    for flight_id, flight_df in df.groupby("flight_id"):
        if flight_df["attack_type"].iloc[0] == "none":
            assert (flight_df["label"] == 0).all()
        else:
            # attack flights: label switches from 0 to 1 exactly once (single onset)
            assert flight_df["label"].sum() > 0
            diffs = np.diff(flight_df["label"].values)
            assert (diffs >= 0).all(), "label should not flicker back to 0 after onset"
            assert diffs.sum() == 1


def test_reproducible_with_same_seed():
    df1 = _make_gen(seed=7).generate()
    df2 = _make_gen(seed=7).generate()
    assert df1.equals(df2)


def test_different_seed_changes_output():
    df1 = _make_gen(seed=1).generate()
    df2 = _make_gen(seed=2).generate()
    assert not df1.equals(df2)


def test_depots_are_non_iid_in_attack_prevalence():
    gen = _make_gen(num_depots=8, flights_per_depot=1)
    prevalences = np.stack([p.attack_prevalence for p in gen.depot_profiles])
    # Not all depots should have (near-)identical attack-type mixes.
    assert prevalences.std(axis=0).sum() > 0.01


def test_metadata_matches_config():
    gen = _make_gen(seed=99)
    meta = gen.metadata()
    assert meta["seed"] == 99
    assert meta["attack_types"] == ATTACK_TYPES
    assert len(meta["depot_attack_prevalence"]) == gen.num_depots

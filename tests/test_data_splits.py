"""Tests for flight-level splitting and processed-output guards (P02.6 acceptance: no flight in two splits)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.common import PROCESSED, assert_disjoint, split_by_flight  # noqa: E402


def _flights(n_per_class=20, classes=("normal", "gps", "alt"), sessions=None):
    rows = []
    for c in classes:
        for i in range(n_per_class):
            rows.append({"flight_id": f"{c}_{i:02d}", "class": c,
                         "session": f"s{i % sessions}" if sessions else None})
    return pd.DataFrame(rows)


def test_split_is_disjoint_complete_and_stratified():
    f = _flights()
    s = split_by_flight(f, seed=0)
    all_ids = s["train"] + s["val"] + s["test"]
    assert sorted(all_ids) == sorted(f.flight_id) and len(set(all_ids)) == len(all_ids)
    for c in ("normal", "gps", "alt"):
        test_c = [i for i in s["test"] if i.startswith(c)]
        assert len(test_c) == 4  # 20% of 20


def test_split_is_deterministic_and_seed_sensitive():
    f = _flights()
    assert split_by_flight(f, seed=0) == split_by_flight(f, seed=0)
    assert split_by_flight(f, seed=0) != split_by_flight(f, seed=1)


def test_group_split_keeps_sessions_together():
    f = _flights(n_per_class=30, sessions=10)
    s = split_by_flight(f, seed=0, group_col="session")
    where = {}
    for name in ("train", "val", "test"):
        for fid in s[name]:
            sess = f.set_index("flight_id").loc[fid, "session"]
            where.setdefault(sess, set()).add(name)
    assert all(len(v) == 1 for v in where.values())


def test_assert_disjoint_raises_on_overlap():
    with pytest.raises(AssertionError):
        assert_disjoint({"train": ["a", "b"], "test": ["b"]})


@pytest.mark.parametrize("ds", ["uav_attack", "mendeley", "alfa", "uav_nidd", "uav_sead", "rflymad"])
def test_processed_splits_are_disjoint(ds):
    p = PROCESSED / ds / "splits.json"
    if not p.exists():
        pytest.skip(f"{ds} not built")
    s = json.loads(p.read_text())
    assert_disjoint({k: v for k, v in s.items() if isinstance(v, list)})
    flights = pd.read_csv(PROCESSED / ds / "flights.csv")["flight_id"]
    listed = {i for v in s.values() if isinstance(v, list) for i in v}
    assert listed <= set(flights), "split lists a flight that is not in flights.csv"

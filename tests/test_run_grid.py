"""P07.4: grid expansion counts and config hashing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiments.v2 import run_grid as G  # noqa: E402


def _count(name):
    return G.count(G.load_config(name)[0])


def test_plan_counts_match_where_the_plan_is_exact():
    assert _count("e4_main.yaml")["total_runs"] == 1040
    assert _count("e4_main.yaml")["executable_runs"] == 1040 - 60     # Bulyan f=4: 6 attacks x 10 seeds
    assert _count("e5_secondary.yaml")["total_runs"] == 400
    assert _count("e9_privacy.yaml")["total_runs"] == 360


def test_e6_validity_map_counts():
    c = _count("e6_validity.yaml")
    assert c["blocks"]["clean"]["runs"] == 4 * 3 * 10
    # f values per K: 5->1..2, 8->1..3, 10->1..4, 15->1..7 = 16; x 3 aggregators x 2 attacks x 10 seeds
    assert c["blocks"]["attacked"]["runs"] == 16 * 3 * 2 * 10
    # Bulyan executable only while K - 4f >= 1: (5:1, 8:1, 10:2, 15:3) = 7 f values
    assert c["blocks"]["attacked"]["executable"] == (16 * 2 + 7) * 2 * 10


def test_config_hashes_unique_and_stable():
    c, gh = G.load_config("e4_main.yaml")
    runs = G.expand(c)
    hs = [r["config_hash"] for r in runs]
    assert len(set(hs)) == len(hs)
    assert G.expand(c)[0]["config_hash"] == hs[0] and gh == G.load_config("e4_main.yaml")[1]


def test_smoke_grids_expand_for_every_config():
    for name in ("e3_detection", "e4_main", "e4_supp", "e5_secondary", "e6_validity", "e9_privacy"):
        c, _ = G.load_config(f"{name}.yaml")
        assert 0 < len(G.expand(c, smoke=True)) < 40, name

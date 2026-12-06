"""P03 acceptance: each attack flight's label onset matches its injection log (10 random flights), plus
manifest and JS-divergence helpers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tools.d2_noniid import js_divergence  # noqa: E402

PROC = ROOT / "data" / "processed" / "px4sih"
INJ = ROOT / "data" / "raw" / "px4sih" / "injections"


def test_js_divergence_bounds():
    p = np.array([1.0, 0, 0]); q = np.array([0, 1.0, 0])
    assert js_divergence(p, p) == pytest.approx(0.0)
    assert js_divergence(p, q) == pytest.approx(1.0)
    assert 0 < js_divergence(np.array([3.0, 1, 1]), np.array([1.0, 1, 3])) < 1


@pytest.mark.skipif(not (PROC / "windows.csv.gz").exists(), reason="D2 not built")
def test_label_onset_matches_injection_log_on_10_random_flights():
    flights = pd.read_csv(PROC / "flights.csv")
    attacks = flights[flights.flight_label == 1]
    rng = np.random.Generator(np.random.PCG64(2026))
    pick = rng.choice(attacks["flight_id"].to_numpy(), size=min(10, len(attacks)), replace=False)
    w = pd.read_csv(PROC / "windows.csv.gz", usecols=["flight_id", "t_start", "t_end", "label", "onset"])
    for fid in pick:
        rec = json.loads((INJ / f"{fid}.json").read_text())
        tau = (rec["tau_us"] - rec["frame_t0_us"]) / 1e6
        g = w[w.flight_id == fid]
        assert g["onset"].iloc[0] == pytest.approx(tau, abs=1e-6), fid
        first_pos = g[g.label == 1]["t_start"].min()
        assert (g[g.t_end < tau]["label"] == 0).all(), fid       # nothing labelled before the injection
        assert (g[g.t_start >= tau]["label"] == 1).all(), fid    # everything after it is labelled
        assert first_pos <= tau + 1.0, fid                       # first positive window contains tau

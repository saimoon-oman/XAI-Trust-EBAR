"""Unit tests for D2 attack injection (src/sim/px4/inject.py). Synthetic inputs only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.schema import CHANNEL_NAMES, harmonise  # noqa: E402
from sim.px4 import inject as inj  # noqa: E402

R = inj.R_EARTH


def _gps(n=100, hz=5, lat0=43.0, lon0=-79.0):
    t = (np.arange(n) * (1_000_000 // hz) + 1_000_000).astype(np.int64)
    return pd.DataFrame({"timestamp": t, "lat": np.full(n, int(lat0 * 1e7)), "lon": np.full(n, int(lon0 * 1e7)),
                         "vel_n_m_s": np.zeros(n), "vel_e_m_s": np.zeros(n), "vel_m_s": np.zeros(n),
                         "satellites_used": np.full(n, 12), "eph": np.full(n, 0.8)})


def _north_m(df, lat0=43.0):
    return np.radians(df["lat"].to_numpy() * 1e-7 - lat0) * R


def test_overt_spoof_is_a_step_after_tau_only():
    g = _gps()
    tau = int(g.timestamp.iat[50])
    out = inj.spoof_gps({"vehicle_gps_position": g}, tau, "overt", 0.5, 60.0, 0.0)["vehicle_gps_position"]
    north = _north_m(out)
    assert np.allclose(north[:50], 0, atol=0.02)
    assert np.allclose(north[50:], 60.0, atol=0.05)
    assert (out["satellites_used"] == 12).all() and (out["eph"] == 0.8).all()  # plausibility kept
    assert (g["lat"] == int(43.0 * 1e7)).all()  # input not modified


def test_stealthy_spoof_drifts_with_consistent_velocity():
    g = _gps()
    tau = int(g.timestamp.iat[20])
    out = inj.spoof_gps({"vehicle_gps_position": g}, tau, "stealthy", 0.8, 50.0, 90.0)["vehicle_gps_position"]
    east = np.radians(out["lon"].to_numpy() * 1e-7 + 79.0) * R * np.cos(np.radians(43.0))
    dt = (out.timestamp.to_numpy() - tau) / 1e6
    assert np.allclose(east[20:], 0.8 * dt[20:], atol=0.05)
    assert np.allclose(out["vel_e_m_s"].to_numpy()[20:], 0.8) and np.allclose(out["vel_e_m_s"].to_numpy()[:20], 0.0)
    fr = harmonise({"vehicle_gps_position": out})
    assert np.nanmax(fr["gps_pos_resid"]) < 0.1  # velocity-consistent drift is invisible to the GNSS-only residual


def test_mask_policy_blanks_same_channels_everywhere():
    t = (np.arange(30) * 100_000 + 1_000_000).astype(np.int64)
    fr = harmonise({"estimator_innovations": pd.DataFrame({"timestamp": t, "gps_hpos[0]": np.ones(30), "gps_hpos[1]": np.ones(30)}),
                    "battery_status": pd.DataFrame({"timestamp": t, "voltage_v": np.full(30, 12.0)})})
    m = inj.mask_channels(fr)
    for c in inj.D2_MASKED_CHANNELS:
        assert m[c].isna().all() and (m[f"m_{c}"] == 0).all()
    assert (m["m_batt_v"] == fr["m_batt_v"]).all()


def _frame(n=200):
    t = (np.arange(n) * 100_000 + 1_000_000).astype(np.int64)
    return harmonise({"battery_status": pd.DataFrame({"timestamp": t, "voltage_v": 12.0 - np.arange(n) * 0.001})})


def test_replay_copies_from_t_minus_lag_and_regresses_counter():
    fr = inj.add_synthetic(_frame(), np.random.Generator(np.random.PCG64(0)), None, None)
    r = inj.finalize_synthetic(inj.replay(fr, tau_s=10.0, lag_s=4.0, value_cols=CHANNEL_NAMES))
    i = 100  # t = 10.0 s
    assert r["batt_v"].iat[i] == fr["batt_v"].iat[i - 40]
    assert r["batt_v"].iat[i + 5] == fr["batt_v"].iat[i - 35]
    assert r["batt_v"].iat[i - 1] == fr["batt_v"].iat[i - 1]
    assert r["syn_seq_delta"].iat[i] == pytest.approx(-39.0)
    assert (np.delete(r["syn_seq_delta"].to_numpy(), i) == 1.0).all()


def test_seal_excursion_only_after_tau_and_synthetic_present():
    rng = np.random.Generator(np.random.PCG64(1))
    base = inj.add_synthetic(_frame(1000), np.random.Generator(np.random.PCG64(1)), None, None)  # same rng draws, no tamper
    fr = inj.finalize_synthetic(inj.add_synthetic(_frame(1000), rng, tau_s=8.0, seal_jump_c=10.0))
    before, after = fr[fr.t_s < 8.0], fr[fr.t_s >= 8.0]
    assert (before["syn_seal_ok"] == 1).all() and (after["syn_seal_ok"] == 0).all()
    excursion = fr["syn_cargo_temp"].to_numpy() - base["syn_cargo_temp"].to_numpy()
    assert np.allclose(excursion[fr.t_s < 8.0], 0.0)
    assert excursion[-1] == pytest.approx(10.0)  # full jump once the 60 s ramp has completed
    for c in inj.SYN_CHANNELS:
        assert (fr[f"m_{c}"] == 1).all()


def test_onset_from_arming_window_and_dropout_from_command():
    st = pd.DataFrame({"timestamp": [0, 10_000_000, 20_000_000, 120_000_000, 130_000_000], "arming_state": [1, 2, 2, 2, 1]})
    assert inj.arming_window_us(st) == (10_000_000, 130_000_000)
    assert inj.onset_us(st, 0.5) == 70_000_000
    cmd = pd.DataFrame({"timestamp": [5, 84_640_000], "command": [176, 420], "param1": [0.0, 4.0], "param2": [0.0, 1.0]})
    assert inj.dropout_onset_us(cmd) == (84_640_000, "gps")
    assert inj.dropout_onset_us(cmd.iloc[:1]) is None

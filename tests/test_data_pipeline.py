"""Unit tests for src/data schema, readers and windowing (P02). Synthetic inputs only."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.schema import CHANNEL_NAMES, DT_US, harmonise, resample  # noqa: E402
from data.ulog_io import load_merged_csv  # noqa: E402
from data.windowing import WIN, feature_names, make_windows  # noqa: E402


def _topic(t_us, **fields):
    return pd.DataFrame({"timestamp": np.asarray(t_us, dtype=np.int64), **{k: np.asarray(v, float) for k, v in fields.items()}})


def _t(seconds, hz):
    return (np.arange(0, seconds * hz) * (1_000_000 // hz) + 1_000_000).astype(np.int64)


# ---------- resample ----------
def test_resample_hold_limit_and_mask():
    t = np.array([0, 1_000_000], dtype=np.int64)  # 1 Hz
    grid = np.arange(0, 1_000_001, DT_US, dtype=np.int64)
    v, m = resample(t, np.array([1.0, 2.0]), grid)
    # samples 0..0.5 s inherit 1.0; 0.6..0.9 s are too old -> NaN, mask 0
    assert np.all(v[:6] == 1.0) and np.all(m[:6] == 1)
    assert np.all(np.isnan(v[6:10])) and np.all(m[6:10] == 0)
    assert v[10] == 2.0 and m[10] == 1


def test_resample_before_first_sample_is_missing():
    v, m = resample(np.array([500_000]), np.array([3.0]), np.array([0, 100_000, 500_000]))
    assert np.isnan(v[0]) and m[0] == 0 and v[2] == 3.0


# ---------- version mapping ----------
def test_old_and_new_innovation_topics_map_to_same_channel():
    t = _t(3, 10)
    new = {"estimator_innovations": _topic(t, **{"gps_hpos[0]": np.full(t.size, 3.0), "gps_hpos[1]": np.full(t.size, 4.0)})}
    old = {"ekf2_innovations": _topic(t, **{"vel_pos_innov[3]": np.full(t.size, 3.0), "vel_pos_innov[4]": np.full(t.size, 4.0)})}
    a, b = harmonise(new), harmonise(old)
    assert np.allclose(a["innov_hpos"].dropna(), 5.0) and np.allclose(b["innov_hpos"].dropna(), 5.0)


def test_gps_topic_rename_sensor_gps():
    t = _t(2, 5)
    fr = harmonise({"sensor_gps": _topic(t, eph=np.full(t.size, 1.5))})
    assert np.nanmax(fr["gps_eph"]) == 1.5


# ---------- masks: no silent zero-fill ----------
def test_missing_channels_are_nan_with_zero_mask():
    t = _t(3, 10)
    fr = harmonise({"battery_status": _topic(t, voltage_v=np.full(t.size, 12.0), current_a=np.full(t.size, 1.0))})
    for c in CHANNEL_NAMES:
        if c in ("batt_v", "batt_i"):
            assert fr[f"m_{c}"].mean() > 0.9
        else:
            assert fr[c].isna().all() and (fr[f"m_{c}"] == 0).all(), c


def test_dropout_gap_becomes_nan_not_zero():
    t = np.concatenate([_t(2, 10), _t(2, 10) + 5_000_000])  # 2 s, 3 s gap, 2 s
    fr = harmonise({"battery_status": _topic(t, voltage_v=np.full(t.size, 12.0))})
    gap = fr[(fr.t_us > t[19] + 600_000) & (fr.t_us < t[20])]
    assert len(gap) > 20 and gap["batt_v"].isna().all() and (gap["m_batt_v"] == 0).all()
    assert not (fr["batt_v"] == 0).any()


def test_no_fillna_zero_in_src_data():
    hits = subprocess.run(["grep", "-rn", "fillna(0", str(ROOT / "src" / "data")], capture_output=True, text=True)
    assert hits.stdout == "", hits.stdout


# ---------- derived channels ----------
def test_gps_ekf_divergence_metres():
    t = _t(2, 10)
    lat0, lon0 = 43.0, -79.0
    gps = _topic(t, lat=np.full(t.size, (lat0 + 1e-4) * 1e7), lon=np.full(t.size, lon0 * 1e7))
    gpos = _topic(t, lat=np.full(t.size, lat0), lon=np.full(t.size, lon0))
    fr = harmonise({"vehicle_gps_position": gps, "vehicle_global_position": gpos})
    assert abs(np.nanmedian(fr["gps_ekf_hdiv"]) - 11.12) < 0.05  # 1e-4 deg latitude ~ 11.12 m


def test_attitude_error_angle():
    t = _t(2, 10)
    c, s = np.cos(0.05), np.sin(0.05)  # 0.1 rad rotation about x
    att = _topic(t, **{"q[0]": np.full(t.size, c), "q[1]": np.full(t.size, s), "q[2]": np.zeros(t.size), "q[3]": np.zeros(t.size)})
    sp = _topic(t, **{"q_d[0]": np.ones(t.size), "q_d[1]": np.zeros(t.size), "q_d[2]": np.zeros(t.size), "q_d[3]": np.zeros(t.size)})
    fr = harmonise({"vehicle_attitude": att, "vehicle_attitude_setpoint": sp})
    assert abs(np.nanmedian(fr["att_err"]) - 0.1) < 1e-6


# ---------- merged CSV reader ----------
def test_merged_csv_splits_topics_without_padding(tmp_path):
    p = tmp_path / "f.csv"
    pd.DataFrame({
        "timestamp": [1, 2, 3, 4],
        "battery_status.voltage_v": [12.0, np.nan, 11.9, np.nan],
        "vehicle_air_data.baro_alt_meter": [np.nan, 100.0, np.nan, 101.0],
        "unrelated_topic.x": [1, 2, 3, 4],
    }).to_csv(p, index=False)
    top = load_merged_csv(p)
    assert set(top) == {"battery_status", "vehicle_air_data"}
    assert list(top["battery_status"]["timestamp"]) == [1, 3]
    assert list(top["vehicle_air_data"]["baro_alt_meter"]) == [100.0, 101.0]


# ---------- windowing ----------
def _frame(seconds=5):
    t = _t(seconds, 10)
    return harmonise({"battery_status": _topic(t, voltage_v=np.linspace(12, 11, t.size))})


def test_window_count_shape_and_names():
    fr = _frame(5)
    w = make_windows(fr, "f1")
    assert len(w) == len(fr) // WIN
    assert list(w.columns[5:]) == feature_names()
    assert w["flight_id"].eq("f1").all()


def test_window_label_after_onset_and_intervals():
    fr = _frame(6)
    w = make_windows(fr, "f", onset_s=3.05)
    assert w["label"].tolist() == [0, 0, 0, 1, 1, 1]
    w2 = make_windows(fr, "f", label_intervals_s=[(1.2, 1.3)])
    assert w2["label"].tolist() == [0, 1, 0, 0, 0, 0]


def test_window_stats_and_missing_channel():
    fr = _frame(3)
    w = make_windows(fr, "f")
    assert (w["batt_v__mfrac"] == 1.0).all()
    assert (w["batt_v__delta"] < 0).all()  # voltage decreasing
    assert w["gps_eph__mean"].isna().all() and (w["gps_eph__mfrac"] == 0).all()


def test_window_partial_presence_uses_present_samples_only():
    t = _t(1, 10)
    v = np.full(t.size, 5.0)
    fr = harmonise({"battery_status": _topic(t[:3], voltage_v=v[:3])}, t_start_us=int(t[0]), t_end_us=int(t[-1]))
    w = make_windows(fr, "f")
    assert w.loc[0, "batt_v__mean"] == 5.0 and w.loc[0, "batt_v__mfrac"] == pytest.approx(0.8)


def test_hpos_falls_back_to_vision_when_gps_not_fused():
    t = _t(2, 10)
    innov = _topic(t, **{"gps_hpos[0]": np.zeros(t.size), "gps_hpos[1]": np.zeros(t.size),
                         "ev_hpos[0]": np.full(t.size, 0.6), "ev_hpos[1]": np.full(t.size, 0.8)})
    fr = harmonise({"estimator_innovations": innov})
    assert np.allclose(fr["innov_hpos"].dropna(), 1.0)


def test_gps_pos_resid_flags_unexplained_step_only():
    t = _t(6, 5)  # 5 Hz GPS
    v_n = 5.0
    lat0 = 43.0
    north = v_n * (t - t[0]) / 1e6
    lat = lat0 + north / 111_195.0  # 1 deg latitude ~ 111.195 km on the 6371 km sphere used by the schema
    step = (t >= t[15]).astype(float) * 40.0 / 111_195.0  # 40 m unexplained jump
    def gps(latv):
        return {"vehicle_gps_position": _topic(t, lat=latv * 1e7, lon=np.full(t.size, -79.0 * 1e7),
                                               vel_n_m_s=np.full(t.size, v_n), vel_e_m_s=np.zeros(t.size))}
    clean = harmonise(gps(lat))["gps_pos_resid"].dropna()
    spoof = harmonise(gps(lat + step))["gps_pos_resid"].dropna()
    assert clean.max() < 0.05
    assert spoof.max() == pytest.approx(40.0, abs=0.1)

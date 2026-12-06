"""Attack injection for D2 (P03.4). Post-hoc attacks are pure functions of logged data.

| attack          | mode        | what changes                                                                 |
|-----------------|-------------|------------------------------------------------------------------------------|
| gps_spoofing    | post-hoc    | GPS lat/lon after tau: stealthy = drift v*(t-tau) with matching velocity;    |
|                 |             | overt = step S. Sat count / HDOP untouched. EKF unaware -> EKF-coupled       |
|                 |             | horizontal channels are masked in ALL D2 flights (D2_MASKED_CHANNELS).       |
| replay          | post-hoc    | for t >= tau every channel (and mask) = its value at t - lag (same flight);  |
|                 |             | synthetic message-sequence counter regresses at tau; jitter 0.               |
| sensor_dropout  | closed-loop | PX4 failure injection (`<gps|baro|mag> off`) during the flight; onset read   |
|                 |             | from the log (vehicle_command MAV_CMD_INJECT_FAILURE = 420).                 |
| seal_tamper     | synthetic   | syn_seal_ok 1 -> 0 and cargo temperature/humidity excursion after tau.       |
|                 |             | SYNTHETIC channels exist in every D2 flight; label as synthetic in tables.   |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAV_CMD_INJECT_FAILURE = 420
FAILURE_UNIT = {0: "gyro", 1: "accel", 2: "mag", 3: "baro", 4: "gps"}
# EKF-coupled horizontal channels cannot be faked post-hoc; masked uniformly so the mask cannot leak the label.
D2_MASKED_CHANNELS = ("innov_hpos", "innov_hvel", "ekf_pos_ratio", "ekf_vel_ratio", "gps_ekf_hdiv")
SYN_CHANNELS = ("syn_seq_delta", "syn_seal_ok", "syn_cargo_temp", "syn_cargo_hum")
GPS_TOPICS = ("vehicle_gps_position", "sensor_gps")
R_EARTH = 6_371_000.0


def arming_window_us(vehicle_status: pd.DataFrame) -> tuple[int, int]:
    """First arm and last disarm time (PX4 us) from vehicle_status.arming_state (2 = armed)."""
    armed = vehicle_status["arming_state"].to_numpy() == 2
    if not armed.any():
        raise ValueError("vehicle never armed")
    t = vehicle_status["timestamp"].to_numpy(np.int64)
    i0 = int(np.argmax(armed))
    last = len(armed) - 1 - int(np.argmax(armed[::-1]))
    t_end = int(t[last + 1]) if last + 1 < len(t) else int(t[last])
    return int(t[i0]), t_end


def onset_us(vehicle_status: pd.DataFrame, onset_frac: float) -> int:
    a, b = arming_window_us(vehicle_status)
    return int(a + onset_frac * (b - a))


def dropout_onset_us(vehicle_command: pd.DataFrame | None) -> tuple[int, str] | None:
    if vehicle_command is None or "command" not in vehicle_command:
        return None
    m = vehicle_command["command"].to_numpy() == MAV_CMD_INJECT_FAILURE
    m &= vehicle_command["param2"].to_numpy() != 0  # failure type != OK
    if not m.any():
        return None
    i = int(np.argmax(m))
    return int(vehicle_command["timestamp"].iat[i]), FAILURE_UNIT.get(int(vehicle_command["param1"].iat[i]), "unknown")


def spoof_gps(topics: dict, tau_us: int, mode: str, v_ms: float, step_m: float, dir_deg: float) -> dict:
    """Return a copy of ``topics`` with GPS position (and, if stealthy, velocity) spoofed after tau."""
    out = dict(topics)
    th = np.radians(dir_deg)
    un, ue = np.cos(th), np.sin(th)
    for name in GPS_TOPICS:
        df = topics.get(name)
        if df is None or not len(df):
            continue
        df = df.copy()
        t = df["timestamp"].to_numpy(np.int64)
        after = t >= tau_us
        dist = v_ms * (t - tau_us) / 1e6 if mode == "stealthy" else np.full(t.shape, float(step_m))
        dist = np.where(after, dist, 0.0)
        if "lat" in df:
            lat_deg = df["lat"].to_numpy(np.float64) * 1e-7
            dlat = np.degrees(dist * un / R_EARTH)
            dlon = np.degrees(dist * ue / (R_EARTH * np.cos(np.radians(lat_deg))))
            df["lat"] = np.round((lat_deg + dlat) * 1e7).astype(df["lat"].dtype)
            df["lon"] = np.round((df["lon"].to_numpy(np.float64) * 1e-7 + dlon) * 1e7).astype(df["lon"].dtype)
        if "latitude_deg" in df:
            lat_deg = df["latitude_deg"].to_numpy(np.float64)
            df["latitude_deg"] = lat_deg + np.degrees(dist * un / R_EARTH)
            df["longitude_deg"] = df["longitude_deg"].to_numpy(np.float64) + np.degrees(dist * ue / (R_EARTH * np.cos(np.radians(lat_deg))))
        if mode == "stealthy" and {"vel_n_m_s", "vel_e_m_s"} <= set(df.columns):
            df.loc[after, "vel_n_m_s"] = df.loc[after, "vel_n_m_s"] + v_ms * un
            df.loc[after, "vel_e_m_s"] = df.loc[after, "vel_e_m_s"] + v_ms * ue
            if "vel_m_s" in df:
                df["vel_m_s"] = np.hypot(df["vel_n_m_s"], df["vel_e_m_s"])
        out[name] = df
    return out


def mask_channels(frame: pd.DataFrame, channels=D2_MASKED_CHANNELS) -> pd.DataFrame:
    frame = frame.copy()
    for c in channels:
        frame[c] = np.nan
        frame[f"m_{c}"] = 0
    return frame


def add_synthetic(frame: pd.DataFrame, rng: np.random.Generator, tau_s: float | None, seal_jump_c: float | None) -> pd.DataFrame:
    """Synthetic sequence counter and cargo-seal channels (present in every D2 flight)."""
    frame = frame.copy()
    n = len(frame)
    frame["syn_seq"] = np.arange(n, dtype=float)
    temp = 4.0 + np.cumsum(rng.normal(0, 0.01, n))           # cold-chain ~4 C random walk
    hum = 50.0 + np.cumsum(rng.normal(0, 0.05, n))
    seal = np.ones(n)
    if seal_jump_c is not None and tau_s is not None:
        after = frame["t_s"].to_numpy() >= tau_s
        ramp = np.clip((frame["t_s"].to_numpy() - tau_s) / 60.0, 0, 1)
        temp = temp + seal_jump_c * ramp * after
        hum = hum + 15.0 * ramp * after
        seal[after] = 0.0
    frame["syn_seal_ok"], frame["syn_cargo_temp"], frame["syn_cargo_hum"] = seal, temp, hum
    return frame


def replay(frame: pd.DataFrame, tau_s: float, lag_s: float, value_cols) -> pd.DataFrame:
    """For t >= tau, copy every value/mask column (and the sequence counter) from t - lag."""
    frame = frame.copy()
    t = frame["t_s"].to_numpy()
    lag = int(round(lag_s * 10))
    idx = np.flatnonzero(t >= tau_s)
    src = idx - lag
    keep = src >= 0
    idx, src = idx[keep], src[keep]
    cols = list(value_cols) + [f"m_{c}" for c in value_cols if f"m_{c}" in frame] + ["syn_seq"]
    for c in cols:
        v = frame[c].to_numpy().copy()
        v[idx] = v[src]
        frame[c] = v
    return frame


def finalize_synthetic(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn the counter into a per-sample delta (+1 normally, negative jump at a replay splice)."""
    frame = frame.copy()
    seq = frame.pop("syn_seq").to_numpy()
    frame["syn_seq_delta"] = np.concatenate([[1.0], np.diff(seq)])
    for c in SYN_CHANNELS:
        frame[f"m_{c}"] = 1
    return frame

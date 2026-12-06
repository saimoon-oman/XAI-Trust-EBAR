"""Harmonised onboard-telemetry schema (P02.3).

A flight is converted into a 10 Hz frame with one column per channel in CHANNELS and one
presence-mask column ``m_<channel>`` (1 = a real sample at most MAX_HOLD_S old, 0 = missing).
Missing values stay NaN: nothing is ever zero-filled.

Sources are a mapping ``topic -> DataFrame`` with a ``timestamp`` column in microseconds and
PX4 field columns (e.g. ``vel_pos_innov[3]``). Each channel lists alternative recipes, tried in
order, to cover PX4 v1.8-v1.14 topic renames (see TOPIC_ALIASES and docs/schema.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

RATE_HZ = 10
DT_US = 1_000_000 // RATE_HZ
MAX_HOLD_S = 0.5  # forward-fill limit; older samples become NaN + mask 0

# Topic renames across PX4 versions: canonical name -> alternatives (first found wins).
TOPIC_ALIASES: dict[str, tuple[str, ...]] = {
    "gps": ("vehicle_gps_position", "sensor_gps"),
    "innov_new": ("estimator_innovations",),          # PX4 >= 1.11
    "innov_old": ("ekf2_innovations",),               # PX4 <= 1.10
    "est_status": ("estimator_status",),
    "imu": ("sensor_combined",),
    "air": ("vehicle_air_data",),                     # PX4 >= 1.10 baro
    "mag": ("vehicle_magnetometer",),                 # PX4 >= 1.10 mag
    "battery": ("battery_status",),
    "radio": ("radio_status",),
    "telem": ("telemetry_status",),
    "cpu": ("cpuload",),
    "gpos": ("vehicle_global_position",),
    "att": ("vehicle_attitude",),
    "att_sp": ("vehicle_attitude_setpoint",),
}

Topics = Mapping[str, pd.DataFrame]
Series = tuple[np.ndarray, np.ndarray]  # (timestamp_us int64, values float64)


def resolve(topics: Topics, canonical: str) -> pd.DataFrame | None:
    for name in TOPIC_ALIASES[canonical]:
        df = topics.get(name)
        if df is not None and len(df):
            return df
    return None


def _cols(df: pd.DataFrame, *names: str) -> bool:
    return all(n in df.columns for n in names)


def _series(df: pd.DataFrame, values) -> Series:
    t = df["timestamp"].to_numpy(dtype=np.int64)
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    return t[ok], v[ok]


def _field(canonical: str, field: str, scale: float = 1.0) -> Callable[[Topics], Series | None]:
    def f(topics: Topics):
        df = resolve(topics, canonical)
        if df is None or field not in df.columns:
            return None
        return _series(df, df[field].to_numpy(dtype=np.float64) * scale)
    return f


def _norm(canonical: str, fields: Sequence[str]) -> Callable[[Topics], Series | None]:
    def f(topics: Topics):
        df = resolve(topics, canonical)
        if df is None or not _cols(df, *fields):
            return None
        arr = np.stack([df[c].to_numpy(dtype=np.float64) for c in fields], axis=1)
        return _series(df, np.sqrt((arr ** 2).sum(axis=1)))
    return f


def _norm_nonzero(canonical: str, fields: Sequence[str]) -> Callable[[Topics], Series | None]:
    """Like _norm, but treat an all-zero series as 'source not fused' (PX4 >= 1.11 logs zeros for unused aiding)."""
    base = _norm(canonical, fields)

    def f(topics: Topics):
        out = base(topics)
        if out is None or not np.any(out[1] != 0):
            return None
        return out
    return f


def _abs(canonical: str, field: str) -> Callable[[Topics], Series | None]:
    def f(topics: Topics):
        df = resolve(topics, canonical)
        if df is None or field not in df.columns:
            return None
        return _series(df, np.abs(df[field].to_numpy(dtype=np.float64)))
    return f


def _gps_ekf_hdiv(topics: Topics) -> Series | None:
    """Horizontal distance (m) between raw GPS fix and EKF global position (derived)."""
    gps, gpos = resolve(topics, "gps"), resolve(topics, "gpos")
    if gps is None or gpos is None:
        return None
    if _cols(gps, "lat", "lon"):
        glat, glon = gps["lat"].to_numpy(np.float64) * 1e-7, gps["lon"].to_numpy(np.float64) * 1e-7
    elif _cols(gps, "latitude_deg", "longitude_deg"):
        glat, glon = gps["latitude_deg"].to_numpy(np.float64), gps["longitude_deg"].to_numpy(np.float64)
    else:
        return None
    if not _cols(gpos, "lat", "lon"):
        return None
    tg = gps["timestamp"].to_numpy(np.int64)
    te = gpos["timestamp"].to_numpy(np.int64)
    elat = np.interp(tg, te, gpos["lat"].to_numpy(np.float64))  # gpos lat/lon are degrees (float64)
    elon = np.interp(tg, te, gpos["lon"].to_numpy(np.float64))
    inside = (tg >= te[0]) & (tg <= te[-1]) & (glat != 0)
    r = 6_371_000.0
    dn = np.radians(glat - elat) * r
    de = np.radians(glon - elon) * r * np.cos(np.radians(elat))
    return tg[inside], np.hypot(dn, de)[inside]


def _gps_pos_resid(topics: Topics) -> Series | None:
    """GNSS self-consistency (m): |displacement between consecutive fixes - reported velocity * dt| (derived).

    Uses only the GPS topic (no EKF), so it is valid for post-hoc spoofing too. A position step that the
    receiver's own velocity does not explain shows up here; a velocity-consistent (stealthy) drift does not.
    """
    gps = resolve(topics, "gps")
    if gps is None:
        return None
    if _cols(gps, "lat", "lon"):
        lat, lon = gps["lat"].to_numpy(np.float64) * 1e-7, gps["lon"].to_numpy(np.float64) * 1e-7
    elif _cols(gps, "latitude_deg", "longitude_deg"):
        lat, lon = gps["latitude_deg"].to_numpy(np.float64), gps["longitude_deg"].to_numpy(np.float64)
    else:
        return None
    if not _cols(gps, "vel_n_m_s", "vel_e_m_s") or len(gps) < 2:
        return None
    t = gps["timestamp"].to_numpy(np.int64)
    vn, ve = gps["vel_n_m_s"].to_numpy(np.float64), gps["vel_e_m_s"].to_numpy(np.float64)
    r = 6_371_000.0
    dn = np.radians(np.diff(lat)) * r
    de = np.radians(np.diff(lon)) * r * np.cos(np.radians(lat[1:]))
    dt = np.diff(t) / 1e6
    pn, pe = 0.5 * (vn[1:] + vn[:-1]) * dt, 0.5 * (ve[1:] + ve[:-1]) * dt
    ok = (dt > 0) & (dt < 2.0) & (lat[1:] != 0) & (lat[:-1] != 0)
    return t[1:][ok], np.hypot(dn - pn, de - pe)[ok]


def _att_err(topics: Topics) -> Series | None:
    """Angle (rad) between attitude and attitude setpoint (control residual, derived)."""
    att, sp = resolve(topics, "att"), resolve(topics, "att_sp")
    q = [f"q[{i}]" for i in range(4)]
    qd = [f"q_d[{i}]" for i in range(4)]
    if att is None or sp is None or not _cols(att, *q) or not _cols(sp, *qd):
        return None
    ta = att["timestamp"].to_numpy(np.int64)
    ts = sp["timestamp"].to_numpy(np.int64)
    qa = att[q].to_numpy(np.float64)
    qs = np.stack([np.interp(ta, ts, sp[c].to_numpy(np.float64)) for c in qd], axis=1)
    inside = (ta >= ts[0]) & (ta <= ts[-1])
    dot = np.abs((qa * qs).sum(axis=1)) / (np.linalg.norm(qa, axis=1) * np.linalg.norm(qs, axis=1) + 1e-12)
    return ta[inside], (2 * np.arccos(np.clip(dot, 0.0, 1.0)))[inside]


def _first(*recipes: Callable[[Topics], Series | None]) -> Callable[[Topics], Series | None]:
    def f(topics: Topics):
        for r in recipes:
            out = r(topics)
            if out is not None and len(out[0]):
                return out
        return None
    return f


@dataclass(frozen=True)
class Channel:
    name: str
    unit: str
    group: str
    source: str  # human-readable source description (docs/schema.md)
    recipe: Callable[[Topics], Series | None]


CHANNELS: tuple[Channel, ...] = (
    Channel("gps_eph", "m", "gps", "gps.eph", _field("gps", "eph")),
    Channel("gps_epv", "m", "gps", "gps.epv", _field("gps", "epv")),
    Channel("gps_hdop", "-", "gps", "gps.hdop", _field("gps", "hdop")),
    Channel("gps_sats", "count", "gps", "gps.satellites_used", _field("gps", "satellites_used")),
    Channel("gps_noise", "-", "gps", "gps.noise_per_ms", _field("gps", "noise_per_ms")),
    Channel("gps_jamming", "-", "gps", "gps.jamming_indicator", _field("gps", "jamming_indicator")),
    Channel("gps_speed", "m/s", "gps", "gps.vel_m_s", _field("gps", "vel_m_s")),
    Channel("gps_ekf_hdiv", "m", "derived", "|GPS fix - EKF global position| (horizontal)", _gps_ekf_hdiv),
    Channel("gps_pos_resid", "m", "derived", "|GPS displacement between fixes - GPS velocity * dt| (GNSS-only)", _gps_pos_resid),
    Channel("innov_hpos", "m", "ekf",
            "horizontal position innovation of the active aiding source. new: |estimator_innovations.gps_hpos[0:2]|, "
            "else |ev_hpos[0:2]| if GPS not fused; old: |ekf2_innovations.vel_pos_innov[3:5]| (GPS or external vision)",
            _first(_norm_nonzero("innov_new", ["gps_hpos[0]", "gps_hpos[1]"]), _norm_nonzero("innov_new", ["ev_hpos[0]", "ev_hpos[1]"]),
                   _norm("innov_old", ["vel_pos_innov[3]", "vel_pos_innov[4]"]))),
    Channel("innov_hvel", "m/s", "ekf",
            "horizontal velocity innovation of the active aiding source. new: |gps_hvel[0:2]| else |ev_hvel[0:2]|; "
            "old: |vel_pos_innov[0:2]|",
            _first(_norm_nonzero("innov_new", ["gps_hvel[0]", "gps_hvel[1]"]), _norm_nonzero("innov_new", ["ev_hvel[0]", "ev_hvel[1]"]),
                   _norm("innov_old", ["vel_pos_innov[0]", "vel_pos_innov[1]"]))),
    Channel("innov_hgt", "m", "ekf", "new: |baro_vpos|; old: |vel_pos_innov[5]| (active height source)",
            _first(_abs("innov_new", "baro_vpos"), _abs("innov_old", "vel_pos_innov[5]"))),
    Channel("ekf_pos_ratio", "-", "ekf", "estimator_status.pos_test_ratio", _field("est_status", "pos_test_ratio")),
    Channel("ekf_vel_ratio", "-", "ekf", "estimator_status.vel_test_ratio", _field("est_status", "vel_test_ratio")),
    Channel("ekf_hgt_ratio", "-", "ekf", "estimator_status.hgt_test_ratio", _field("est_status", "hgt_test_ratio")),
    Channel("acc_norm", "m/s^2", "imu", "|sensor_combined.accelerometer_m_s2|",
            _norm("imu", ["accelerometer_m_s2[0]", "accelerometer_m_s2[1]", "accelerometer_m_s2[2]"])),
    Channel("gyro_norm", "rad/s", "imu", "|sensor_combined.gyro_rad|",
            _norm("imu", ["gyro_rad[0]", "gyro_rad[1]", "gyro_rad[2]"])),
    Channel("baro_alt", "m", "baro", "vehicle_air_data.baro_alt_meter | sensor_combined.baro_alt_meter (<=1.9)",
            _first(_field("air", "baro_alt_meter"), _field("imu", "baro_alt_meter"))),
    Channel("mag_norm", "gauss", "mag", "|vehicle_magnetometer.magnetometer_ga| | |sensor_combined.magnetometer_ga| (<=1.9)",
            _first(_norm("mag", ["magnetometer_ga[0]", "magnetometer_ga[1]", "magnetometer_ga[2]"]),
                   _norm("imu", ["magnetometer_ga[0]", "magnetometer_ga[1]", "magnetometer_ga[2]"]))),
    Channel("batt_v", "V", "power", "battery_status.voltage_v", _field("battery", "voltage_v")),
    Channel("batt_i", "A", "power", "battery_status.current_a", _field("battery", "current_a")),
    Channel("link_rssi", "-", "link", "radio_status.rssi | telemetry_status.rssi (<=1.9)",
            _first(_field("radio", "rssi"), _field("telem", "rssi"))),
    Channel("link_rx_rate", "B/s", "link", "telemetry_status.rate_rx", _field("telem", "rate_rx")),
    Channel("link_txerr_rate", "B/s", "link", "telemetry_status.rate_txerr", _field("telem", "rate_txerr")),
    Channel("cpu_load", "-", "system", "cpuload.load", _field("cpu", "load")),
    Channel("att_err", "rad", "derived", "angle(vehicle_attitude.q, vehicle_attitude_setpoint.q_d)", _att_err),
)
CHANNEL_NAMES: tuple[str, ...] = tuple(c.name for c in CHANNELS)


def resample(t_us: np.ndarray, v: np.ndarray, grid_us: np.ndarray, max_hold_s: float = MAX_HOLD_S) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order hold onto grid, limited to max_hold_s. Returns (values, mask); missing -> NaN, mask 0."""
    out = np.full(grid_us.shape, np.nan)
    mask = np.zeros(grid_us.shape, dtype=np.int8)
    if len(t_us) == 0:
        return out, mask
    order = np.argsort(t_us, kind="stable")
    t_us, v = t_us[order], v[order]
    idx = np.searchsorted(t_us, grid_us, side="right") - 1
    valid = idx >= 0
    age = np.where(valid, grid_us - t_us[np.clip(idx, 0, None)], np.iinfo(np.int64).max)
    ok = valid & (age <= int(max_hold_s * 1e6))
    out[ok] = v[idx[ok]]
    mask[ok] = 1
    return out, mask


def harmonise(topics: Topics, t_start_us: int | None = None, t_end_us: int | None = None,
              series: Mapping[str, Series] | None = None) -> pd.DataFrame:
    """Build the 10 Hz harmonised frame.

    ``series`` lets non-PX4 adapters (e.g. ALFA/MAVROS) pass channel series directly; they
    override recipes for those channels. Columns: t_us, t_s, <channels>, m_<channels>.
    """
    got: dict[str, Series] = {}
    for ch in CHANNELS:
        s = (series or {}).get(ch.name)
        if s is None:
            s = ch.recipe(topics) if topics else None
        if s is not None and len(s[0]):
            got[ch.name] = s
    if not got:
        raise ValueError("no schema channel could be built from this flight")
    lo = min(int(s[0].min()) for s in got.values()) if t_start_us is None else int(t_start_us)
    hi = max(int(s[0].max()) for s in got.values()) if t_end_us is None else int(t_end_us)
    lo = lo - lo % DT_US + (DT_US if lo % DT_US else 0)  # first grid point at/after lo
    grid = np.arange(lo, hi + 1, DT_US, dtype=np.int64)
    cols: dict[str, np.ndarray] = {"t_us": grid, "t_s": (grid - grid[0]) / 1e6 if len(grid) else grid.astype(float)}
    for ch in CHANNELS:
        if ch.name in got:
            vals, mask = resample(*got[ch.name], grid)
        else:
            vals, mask = np.full(grid.shape, np.nan), np.zeros(grid.shape, dtype=np.int8)
        cols[ch.name] = vals
        cols[f"m_{ch.name}"] = mask
    return pd.DataFrame(cols)


def schema_markdown() -> str:
    lines = ["| Channel | Unit | Group | Source (PX4 topic.field; alternatives by version) |", "|---|---|---|---|"]
    lines += [f"| `{c.name}` | {c.unit} | {c.group} | {c.source} |" for c in CHANNELS]
    return "\n".join(lines)

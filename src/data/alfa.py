"""D4 adapter: ALFA fixed-wing failure dataset (Keipour, Mousaei, Scherer; CMU; doi:10.1184/R1/12707963, CC BY 4.0).

Used ONLY for false-alarm / fault-detection evaluation, never to train the attack model.
Data are ROS/MAVROS topics (CSV, ``%time`` in ns since epoch), so channels are built directly and
passed to ``schema.harmonise(series=...)``; channels ALFA does not log stay NaN with mask 0.

Label rule: onset = first ``%time`` with ``field.data != 0`` in ``*-failure_status-*.csv`` (the value is a
fault-mode code, e.g. 1/2/3; the topic is only published while a fault is active); the fault lasts to the
end of the sequence. ``no_failure`` flights have no such file (all windows 0).
The single ``no_ground_truth`` sequence is excluded.

Channel notes (documented in docs/schema.md):
  gps_eph/epv = sqrt(position_covariance[0] / [8]) of global_position/raw/fix
  baro_alt    = 44330 * (1 - (p / 101325) ** 0.1903) from imu/atm_pressure (Pa)
  mag_norm    = |imu/mag.magnetic_field| converted tesla -> gauss
  batt_v/i    = mavros/battery; voltage == 0.0 means "not measured" on this airframe -> missing
  att_err     = sqrt(d_roll^2 + d_pitch^2) from nav_info commanded vs measured (deg -> rad; yaw excluded)

    python -m data.alfa --build
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RAW, split_by_flight, write_processed
from .schema import harmonise
from .windowing import make_windows

DS = "alfa"
BASE = RAW / "alfa" / "processed" / "processed"


def _read(folder: Path, suffix: str, cols: list[str]) -> pd.DataFrame | None:
    hits = sorted(folder.glob(f"*-{suffix}.csv"))
    if not hits:
        return None
    df = pd.read_csv(hits[0], usecols=lambda c: c in ["%time"] + cols)
    if df.empty or not set(cols) <= set(df.columns):
        return None
    df["t_us"] = (df["%time"] // 1000).astype(np.int64)
    return df


def _s(df, values):
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    return df["t_us"].to_numpy(np.int64)[ok], v[ok]


def fault_class(name: str) -> str:
    n = name.lower()
    if "no_failure" in n:
        return "no_failure"
    kinds = [k for k in ("engine", "aileron", "rudder", "elevator") if k in n]
    if len(kinds) > 1 or "both_ailerons" in n or n.count("aileron") > 1:
        return "multi_surface"
    return kinds[0] if kinds else "unknown"


def onset_us(folder: Path) -> int | None:
    hits = sorted(folder.glob("*-failure_status-*.csv"))
    if not hits:
        return None
    on = []
    for h in hits:
        d = pd.read_csv(h)
        act = d.loc[d["field.data"] != 0, "%time"]
        if len(act):
            on.append(int(act.min()) // 1000)
    return min(on) if on else None


def channels(folder: Path) -> dict:
    s = {}
    fix = _read(folder, "mavros-global_position-raw-fix", ["field.latitude", "field.longitude", "field.position_covariance0", "field.position_covariance8"])
    if fix is not None:
        s["gps_eph"] = _s(fix, np.sqrt(fix["field.position_covariance0"]))
        s["gps_epv"] = _s(fix, np.sqrt(fix["field.position_covariance8"]))
    vel = _read(folder, "mavros-global_position-raw-gps_vel", ["field.twist.linear.x", "field.twist.linear.y"])
    if vel is not None:
        s["gps_speed"] = _s(vel, np.hypot(vel["field.twist.linear.x"], vel["field.twist.linear.y"]))
    glob_ = _read(folder, "mavros-global_position-global", ["field.latitude", "field.longitude"])
    if fix is not None and glob_ is not None:
        tg = fix["t_us"].to_numpy()
        te = glob_["t_us"].to_numpy()
        elat = np.interp(tg, te, glob_["field.latitude"])
        elon = np.interp(tg, te, glob_["field.longitude"])
        r = 6_371_000.0
        dn = np.radians(fix["field.latitude"] - elat) * r
        de = np.radians(fix["field.longitude"] - elon) * r * np.cos(np.radians(elat))
        inside = (tg >= te[0]) & (tg <= te[-1])
        s["gps_ekf_hdiv"] = (tg[inside], np.hypot(dn, de).to_numpy()[inside])
    imu = _read(folder, "mavros-imu-data_raw", [f"field.linear_acceleration.{a}" for a in "xyz"] + [f"field.angular_velocity.{a}" for a in "xyz"])
    if imu is not None:
        s["acc_norm"] = _s(imu, np.sqrt(sum(imu[f"field.linear_acceleration.{a}"] ** 2 for a in "xyz")))
        s["gyro_norm"] = _s(imu, np.sqrt(sum(imu[f"field.angular_velocity.{a}"] ** 2 for a in "xyz")))
    pr = _read(folder, "mavros-imu-atm_pressure", ["field.fluid_pressure"])
    if pr is not None:
        s["baro_alt"] = _s(pr, 44330.0 * (1 - (pr["field.fluid_pressure"] / 101325.0) ** 0.1903))
    mag = _read(folder, "mavros-imu-mag", [f"field.magnetic_field.{a}" for a in "xyz"])
    if mag is not None:
        s["mag_norm"] = _s(mag, 1e4 * np.sqrt(sum(mag[f"field.magnetic_field.{a}"] ** 2 for a in "xyz")))
    bat = _read(folder, "mavros-battery", ["field.voltage", "field.current"])
    if bat is not None:
        measured = bat["field.voltage"] > 0
        if measured.any():
            b = bat[measured]
            s["batt_v"] = _s(b, b["field.voltage"])
            s["batt_i"] = _s(b, b["field.current"])
    roll = _read(folder, "mavros-nav_info-roll", ["field.commanded", "field.measured"])
    pitch = _read(folder, "mavros-nav_info-pitch", ["field.commanded", "field.measured"])
    if roll is not None and pitch is not None:
        tr = roll["t_us"].to_numpy()
        dp = np.interp(tr, pitch["t_us"], pitch["field.commanded"] - pitch["field.measured"])
        dr = (roll["field.commanded"] - roll["field.measured"]).to_numpy()
        s["att_err"] = (tr, np.radians(np.hypot(dr, dp)))
    return s


def build():
    wins, rows = [], []
    for folder in sorted(p for p in BASE.iterdir() if p.is_dir()):
        name = folder.name
        if "no_ground_truth" in name:
            continue
        fid = re.sub(r"^carbonZ_", "", name)
        series = channels(folder)
        frame = harmonise({}, series=series)
        cls = fault_class(name)
        on = onset_us(folder)
        if cls != "no_failure" and on is None:
            raise ValueError(f"{name}: failure flight without failure_status onset")
        onset_s = None if on is None else (on - int(frame["t_us"].iloc[0])) / 1e6
        w = make_windows(frame, fid, onset_s=onset_s)
        wins.append(w)
        rows.append({"flight_id": fid, "class": cls, "flight_label": int(cls != "no_failure"), "onset_s": onset_s,
                     "duration_s": float(frame["t_s"].iloc[-1]), "n_windows": len(w),
                     "emergency_traj": "emr_traj" in name})
    windows = pd.concat(wins, ignore_index=True)
    flights = pd.DataFrame(rows)
    splits = split_by_flight(flights, seed=0)
    splits["method"] = "stratified by fault class, 70/10/20 by flight, seed 0 (PCG64); evaluation-only dataset"
    card = {
        "Dataset": "ALFA: AIR Lab Failure and Anomaly Dataset (Keipour, Mousaei, Scherer), CMU KiltHub",
        "DOI": "10.1184/R1/12707963 (v1)",
        "Licence": "CC BY 4.0",
        "File": "processed.zip (MAVROS CSV per topic); raw/dataflash/telemetry archives not used",
        "Role": "real faults (not attacks): false-alarm and fault-detection evaluation only; never used to train the attack model",
        "Label rule": "onset = first failure_status sample with data != 0 (fault-mode code); fault persists to sequence end; no_ground_truth sequence excluded",
        "Caveat": "fixed-wing ArduPilot/MAVROS telemetry: EKF innovation/test-ratio, link and CPU channels are absent (mask 0)",
    }
    return write_processed(DS, windows, flights, splits, card)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if a.build:
        print("written:", build())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

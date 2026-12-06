"""D9 adapter: RflyMAD real-flight subset (Le, Jin, Cui, Dai, Quan; Beihang Rfly group; arXiv 2311.11340).

Licence: copyright Reliable Flight Control Group, Beihang University; "supposed to be used in
non-commercial situations" (academic use; raw data are not redistributed by us).
Downloaded from the Kaggle mirror xianglile/rflymad: Real-Sensors (GPS, accelerometer, gyroscope,
magnetometer, barometer faults) and Real-No_Fault; ULogs + TestInfo*.xlsx only.

Label rule: TestInfo "Fault injection time" and "Test end time" are seconds since the ULog start
timestamp (verified on GPS-fault flights by the jump in GPS-EKF divergence; ``--verify`` repeats the
check for every GPS-fault flight: 22/43 show a >5x jump exactly inside the interval; the others have weak
injected parameters and keep their injected-fault labels). Window label 1 inside [injection, end]; No_Fault flights all 0.
These are real sensor FAULTS, not attacks.

    python -m data.rflymad --build [--verify]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RAW, split_by_flight, write_processed
from .schema import harmonise
from .ulog_io import load_ulog, ulog_version
from .windowing import make_windows

DS = "rflymad"
BASE = RAW / "rflymad"


def test_info(case_dir: Path) -> dict:
    x = sorted(case_dir.glob("TestInfo*.xlsx"))
    if not x:
        return {}
    df = pd.read_excel(x[0], header=None)
    info = {str(k).strip(): v for k, v in zip(df.iloc[:, 0], df.iloc[:, 1])}
    out = {}
    for key, name in (("Fault injection time", "inject_s"), ("Test end time", "end_s")):
        if key in info and pd.notna(info[key]):
            try:
                out[name] = float(info[key])
            except (TypeError, ValueError):
                pass
    out["fault_id"] = " ".join(str(info.get("Fault ID", "")).split())
    out["fault_param"] = " ".join(str(info.get("Fault parameter", "")).split())
    out["case_id"] = str(info.get("Real Flight case ID", "")).strip()
    return out


def discover() -> list[dict]:
    flights = []
    for part in ("Real-Sensors", "Real-No_Fault"):
        root = BASE / part
        if not root.is_dir():
            continue
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            for case in sorted(p for p in sub.iterdir() if p.is_dir()):
                ulgs = sorted(case.rglob("*.ulg"))
                if not ulgs:
                    continue
                if part == "Real-No_Fault":
                    state, sensor = sub.name, "no_fault"
                else:
                    state, sensor = sub.name.split("-", 1)
                flights.append({"flight_id": f"{part}/{sub.name}/{case.name}", "dir": case, "ulog": ulgs[0],
                                "class": sensor.lower(), "flight_state": state, "n_ulogs": len(ulgs)})
    return flights


def build(verify: bool = False):
    from pyulog import ULog
    wins, rows, checks = [], [], []
    for f in discover():
        info = test_info(f["dir"])
        frame = harmonise(load_ulog(f["ulog"]))
        t_log0 = ULog(str(f["ulog"]), []).start_timestamp
        shift = (t_log0 - int(frame["t_us"].iloc[0])) / 1e6  # ULog start in frame seconds
        iv = []
        if f["class"] != "no_fault":
            if "inject_s" not in info or "end_s" not in info:
                raise ValueError(f"{f['flight_id']}: fault flight without injection/end time in TestInfo")
            iv = [(info["inject_s"] + shift, info["end_s"] + shift)]
        w = make_windows(frame, f["flight_id"], label_intervals_s=iv)
        wins.append(w)
        rows.append({"flight_id": f["flight_id"], "class": f["class"], "flight_state": f["flight_state"],
                     "flight_label": int(bool(iv)), "inject_s": info.get("inject_s"), "end_s": info.get("end_s"),
                     "case_id": info.get("case_id"), "fault_id": info.get("fault_id"),
                     "fault_param": info.get("fault_param"), "px4_version": ulog_version(f["ulog"]),
                     "duration_s": float(frame["t_s"].iloc[-1]), "n_windows": len(w), "n_ulogs": f["n_ulogs"]})
        if verify and f["class"] == "gps" and iv:
            a, b = iv[0]
            inside = frame.loc[(frame.t_s >= a) & (frame.t_s <= b), "gps_ekf_hdiv"].median()
            before = frame.loc[(frame.t_s >= a - 10) & (frame.t_s < a - 1), "gps_ekf_hdiv"].median()
            checks.append({"flight_id": f["flight_id"], "hdiv_before": before, "hdiv_inside": inside})
    if not rows:
        raise FileNotFoundError("no RflyMAD flights found under data/raw/rflymad")
    windows = pd.concat(wins, ignore_index=True)
    flights = pd.DataFrame(rows)
    flights["strat"] = flights["class"] + "/" + flights["flight_state"]
    splits = split_by_flight(flights, seed=0, strat_col="class")
    splits["method"] = "stratified by fault class, 70/10/20 by flight, seed 0 (PCG64)"
    card = {
        "Dataset": "RflyMAD: A Dataset for Multicopter Fault Detection and Health Assessment (Le et al.), real-flight subset",
        "Source": "Kaggle mirror xianglile/rflymad (Real-Sensors, Real-No_Fault; ULog + TestInfo only); paper arXiv 2311.11340",
        "Licence": "copyright Beihang Rfly group; non-commercial use (academic); not redistributed",
        "Role": "real sensor FAULTS (not attacks): GPS/IMU/baro/mag fault detection with known onset, false alarms on No_Fault",
        "Label rule": "window = 1 inside [Fault injection time, Test end time], seconds since ULog start (verified on GPS faults)",
        "Fault strength": ("TestInfo fault parameters are kept in flights.csv (fault_id, fault_param). The GPS-fault onset "
                           "check (onset_check_gps.csv) shows a >5x GPS-EKF divergence jump in 22/43 GPS flights; the rest carry "
                           "weak parameters (scale 0.95-1.05, offsets <= 5 m) and are kept with their injected-fault labels, "
                           "not relabelled. Report results stratified by injected parameter, not by observed effect."),
        "Gap": "the project page lists 82 real 'Sensors noise' flights; no such folder exists in the Kaggle Real-Sensors mirror",
    }
    out = write_processed(DS, windows, flights.drop(columns="strat"), splits, card)
    if verify and checks:
        c = pd.DataFrame(checks)
        c.to_csv(out / "onset_check_gps.csv", index=False)
        print(f"GPS-fault onset check on {len(c)} flights: median hdiv before={c.hdiv_before.median():.2f} m, "
              f"inside={c.hdiv_inside.median():.2f} m; flights with inside > 5x before: "
              f"{int((c.hdiv_inside > 5 * c.hdiv_before).sum())}/{len(c)}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    if a.build:
        print("written:", build(verify=a.verify))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

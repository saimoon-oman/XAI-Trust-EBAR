"""D8 adapter: UAV-SEAD state-estimation anomaly dataset (Kabaoglu & Sariel 2026, arXiv 2602.13900;
Hugging Face aykutkabaoglu/UAV-SEAD_State_Estimation_Anomaly_Dataset, CC BY 4.0).

1,396 real PX4 flights; one merged CSV per flight with ``topic.field`` columns (read with
``ulog_io.load_merged_csv``). Annotations in ``mapping.json``: per flight a class
(Normal / External Position / Global Position / Altitude / Mechanical / Uncategorized) and, for
anomalous classes, time ranges per signal in PX4 boot-clock microseconds.

Label rule: window label 1 if it overlaps any annotated range (union over signals and annotations);
Normal flights 0; Uncategorized flights -1 (unknown, excluded from training and scoring); an anomalous
flight with no annotated range keeps flight label 1 but window label -1 (onset unknown).
These are real ANOMALIES/FAULTS, not attacks (stated in every paper section that uses them).

Split: stratified by flight class, grouped by recording session (top-level date folder) so
near-identical flights from one session never straddle splits; 70/10/20, seed 0.
``hw_sig`` (sensor device ids) is kept per flight to build platform-level FL clients later (P07).

    python -m data.uav_sead --build
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import RAW, split_by_flight, write_processed
from .schema import harmonise
from .ulog_io import NEEDED_TOPICS, load_merged_csv
from .windowing import make_windows

DS = "uav_sead"
BASE = RAW / "uav_sead"
CLASS_KEY = {"Normal": "normal", "External Position": "external_position", "Global Position": "global_position",
             "Altitude": "altitude", "Mechanical": "mechanical", "Uncategorized": "uncategorized"}
HW_COLS = ("sensor_accel.device_id", "sensor_gyro.device_id", "sensor_mag.device_id", "sensor_baro.device_id",
           "vehicle_status.system_type")


def flight_class(annotations: list[dict]) -> str:
    classes = {CLASS_KEY[a["class"]] for a in annotations}
    anomalous = sorted(classes - {"normal", "uncategorized"})
    if len(anomalous) > 1:
        return "multi_anomaly"
    if anomalous:
        return anomalous[0]
    return "uncategorized" if "uncategorized" in classes else "normal"


def intervals_us(annotations: list[dict]) -> list[tuple[int, int]]:
    out = []
    for a in annotations:
        for _signal, ranges in a["ranges"]:
            out += [(int(r[0]), int(r[1])) for r in ranges]
    return out


def hw_signature(path) -> str:
    head = pd.read_csv(path, nrows=0).columns
    cols = [c for c in HW_COLS if c in head]
    if not cols:
        return "unknown"
    d = pd.read_csv(path, usecols=cols)
    vals = [f"{c.split('.')[0]}={int(d[c].dropna().mode().iloc[0])}" if d[c].notna().any() else f"{c.split('.')[0]}=NA" for c in cols]
    return ";".join(vals)


def build():
    mapping = json.loads((BASE / "mapping.json").read_text())
    wins, rows, missing = [], [], []
    for key in sorted(mapping):
        p = BASE / "csv_files_annotated" / f"{key}.csv"
        if not p.exists():
            missing.append(key)
            continue
        ann = mapping[key]["annotations"]
        cls = flight_class(ann)
        frame = harmonise(load_merged_csv(p, NEEDED_TOPICS))
        t0 = int(frame["t_us"].iloc[0])
        iv = [((a - t0) / 1e6, (b - t0) / 1e6) for a, b in intervals_us(ann)]
        no_ranges = cls not in ("normal", "uncategorized") and not iv
        w = make_windows(frame, key, label_intervals_s=iv)
        if cls == "uncategorized" or no_ranges:
            w["label"] = -1  # onset unknown: flight-level label only
        wins.append(w)
        rows.append({"flight_id": key, "class": cls, "flight_label": {"normal": 0, "uncategorized": -1}.get(cls, 1),
                     "session": key.split("/")[0] if "/" in key else "(root)", "hw_sig": hw_signature(p),
                     "duration_s": float(frame["t_s"].iloc[-1]), "n_windows": len(w), "n_ranges": len(iv),
                     "onset_unknown": bool(no_ranges)})
    if missing:
        raise FileNotFoundError(f"{len(missing)} UAV-SEAD flights not downloaded yet, e.g. {missing[:3]}")
    windows = pd.concat(wins, ignore_index=True)
    flights = pd.DataFrame(rows)
    labelled = flights[flights["class"] != "uncategorized"]
    splits = split_by_flight(labelled, seed=0, group_col="session")
    splits["excluded_uncategorized"] = sorted(flights.loc[flights["class"] == "uncategorized", "flight_id"])
    splits["method"] = ("stratified by flight class, grouped by recording session, 70/10/20, seed 0 (PCG64); "
                        "Uncategorized flights excluded (label -1)")
    card = {
        "Dataset": "UAV-SEAD: State Estimation Anomaly Dataset for UAVs (Kabaoglu & Sariel 2026)",
        "Source": "huggingface.co/datasets/aykutkabaoglu/UAV-SEAD_State_Estimation_Anomaly_Dataset (revision in data/raw/uav_sead/_REVISION.txt); paper arXiv 2602.13900",
        "Licence": "CC BY 4.0",
        "Files": "csv_files_annotated/*.csv + mapping.json (raw ULogs not downloaded: same flights, 12 GB)",
        "Role": "real ANOMALIES/FAULTS (not attacks): detection, false-alarm rate, platform-level FL partitions",
        "Label rule": "window = 1 if it overlaps any annotated range (PX4 boot-clock us, union over signals); Normal = 0; Uncategorized = -1",
        "Anomalous flights without ranges": f"{int(flights['onset_unknown'].sum())} (window label -1, flight label 1)",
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

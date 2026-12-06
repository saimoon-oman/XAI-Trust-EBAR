"""D1 adapter: UAV Attack Dataset (Whelan et al., IEEE DataPort, doi:10.21227/00dg-0d12, CC BY 4.0).

Role (user decision 2026-12-01): **real test set only, never trained on.**
  * Live (Pixhawk 4, PX4 v1.11.3): benign, GPS spoofing, GPS jamming. Window labels from the
    authors' row labels in ``Processed/*-merged-gps-only.csv``: onset = first ``malicious`` row's
    timestamp (same PX4 boot clock as the ULog); the attack lasts to the end of the log.
  * Simulated (PX4 v1.10.1 SITL/HITL, 6 airframes x {Normal, GPS Spoofing, Ping DoS}): no onset
    information exists, so windows get label -1 and only the flight-level label is used
    (leave-one-airframe-out flight classification).

    python -m data.uav_attack --summary     # print flights per class and the onset rule
    python -m data.uav_attack --build       # write data/processed/uav_attack/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RAW, write_processed
from .schema import harmonise
from .ulog_io import load_ulog, load_ulog2csv, ulog2csv_prefixes, ulog_version
from .windowing import make_windows

DS = "uav_attack"
BASE = RAW / "uav_attack"
LIVE = BASE / "Live GPS Spoofing and Jamming"
SIM = BASE / "Simulated - OTU Survey"
LIVE_CLASSES = {"Benign Flight": "benign", "GPS Jamming": "gps_jamming", "GPS Spoofing": "gps_spoofing"}
SIM_CLASSES = {"Normal": "benign", "GPS Spoofing": "gps_spoofing", "Ping DoS": "ping_dos"}
ONSET_RULE = ("live: onset = timestamp of the first row labelled 'malicious' in the authors' "
              "Processed/*-merged-gps-only.csv (single contiguous malicious block to end of log); "
              "simulated: no onset available -> window label -1, flight-level label only")


def discover() -> list[dict]:
    flights = []
    for folder, cls in LIVE_CLASSES.items():
        d = LIVE / folder
        ulg = sorted(d.glob("*.ulg"))
        flights.append(dict(flight_id=f"live/{cls}", part="live", airframe="S500-Pixhawk4", cls=cls,
                            folder=d, ulog=ulg[0] if ulg else None))
    for af in sorted(p for p in SIM.iterdir() if p.is_dir()):
        for folder, cls in SIM_CLASSES.items():
            d = af / folder
            if not d.is_dir():
                continue
            ulg = sorted(d.glob("*.ulg"))
            flights.append(dict(flight_id=f"sim/{af.name}/{cls}", part="sim", airframe=af.name, cls=cls,
                                folder=d, ulog=ulg[0] if ulg else None))
    return flights


def live_onset_us(folder: Path) -> int | None:
    proc = sorted((folder / "Processed").glob("*.csv"))
    if not proc:
        return None
    p = pd.read_csv(proc[0], usecols=["timestamp", "label"])
    mal = p.loc[p["label"] == "malicious", "timestamp"]
    if mal.empty:
        return None
    # rule check: one contiguous malicious block that runs to the end of the processed log
    lab = (p["label"] == "malicious").to_numpy()
    first = int(np.argmax(lab))
    if not lab[first:].all():
        raise ValueError(f"{folder}: malicious rows are not one block to the end; onset rule does not apply")
    return int(mal.min())


def load_flight(f: dict) -> tuple[pd.DataFrame, str | None]:
    if f["ulog"] is not None:
        return harmonise(load_ulog(f["ulog"])), ulog_version(f["ulog"])
    prefixes = ulog2csv_prefixes(f["folder"])
    if len(prefixes) != 1:
        raise ValueError(f"{f['folder']}: expected one ulog2csv flight, found {prefixes}")
    return harmonise(load_ulog2csv(f["folder"], prefixes[0])), None


def build() -> Path:
    wins, rows = [], []
    for f in discover():
        frame, ver = load_flight(f)
        flight_label = int(f["cls"] != "benign")
        onset_s = None
        if f["part"] == "live" and flight_label:
            on = live_onset_us(f["folder"])
            onset_s = (on - int(frame["t_us"].iloc[0])) / 1e6
        w = make_windows(frame, f["flight_id"], onset_s=onset_s)
        if f["part"] == "sim" and flight_label:
            w["label"] = -1  # onset unknown
        wins.append(w)
        rows.append(dict(flight_id=f["flight_id"], part=f["part"], airframe=f["airframe"], **{"class": f["cls"]},
                         flight_label=flight_label, onset_s=onset_s, duration_s=float(frame["t_s"].iloc[-1]),
                         n_windows=len(w), px4_version=ver, source="ulog" if f["ulog"] else "ulog2csv"))
    windows = pd.concat(wins, ignore_index=True)
    flights = pd.DataFrame(rows)
    live = flights.loc[flights.part == "live", "flight_id"].tolist()
    sim = flights.loc[flights.part == "sim"]
    splits = {
        "role": "test_only (never used for training; user decision 2026-12-01)",
        "test_live": sorted(live),
        "sim_flight_level": sorted(sim["flight_id"].tolist()),
        "sim_folds": "leave-one-airframe-out over sim_flight_level (group = airframe)",
    }
    card = {
        "Dataset": "UAV Attack Dataset, Whelan, Sangarapillai, Minawi, Almehmadi, El-Khatib (IEEE DataPort, 26 Feb 2020)",
        "DOI": "10.21227/00dg-0d12",
        "Licence": "Creative Commons Attribution (CC BY 4.0); files require a free IEEE login",
        "Paper": "Whelan et al., Novelty-based Intrusion Detection of Sensor Attacks on UAVs, Q2SWinet 2020, doi:10.1145/3416013.3426446",
        "Role": "real test set only (3 live flights); simulated flights used at flight level only",
        "Onset rule": ONSET_RULE,
        "Authors' caveat": "\"This is not the most accurate of the data. We recommend using the live GPS Spoofing and Jamming data if possible.\" (DataPort page, about the simulated part)",
    }
    return write_processed(DS, windows, flights, splits, card)


def summary() -> str:
    fl = discover()
    df = pd.DataFrame([{"part": f["part"], "class": f["cls"], "has_ulog": f["ulog"] is not None} for f in fl])
    lines = ["D1 UAV Attack Dataset: flights per class", df.groupby(["part", "class"]).size().to_string(), "",
             f"flights with raw ULog: {int(df.has_ulog.sum())} / {len(df)} (others read from ulog2csv exports)",
             "", "Attack-onset rule:", "  " + ONSET_RULE]
    for folder in ("GPS Spoofing", "GPS Jamming"):
        on = live_onset_us(LIVE / folder)
        lines.append(f"  live {folder}: first malicious timestamp = {on} us (PX4 boot clock)")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if a.summary or not a.build:
        print(summary())
    if a.build:
        print("written:", build())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

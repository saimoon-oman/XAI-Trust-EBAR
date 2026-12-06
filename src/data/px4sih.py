"""D2 adapter: PX4-SIH multi-depot fleet (ours; P03.5). Depot = FL client.

Per flight (plan in data/raw/px4sih/plan.json, logs in data/raw/px4sih/logs/):
  tau = arm + onset_frac * (disarm - arm) for post-hoc attacks; dropout tau = logged MAV_CMD_INJECT_FAILURE.
  Post-hoc attacks from sim.px4.inject; EKF-coupled horizontal channels masked in ALL flights; synthetic
  cargo/sequence channels in ALL flights. Each applied injection is written to
  data/raw/px4sih/injections/<flight_id>.json (the label check compares windows against it).
Splits: by flight within each depot, stratified by class, 70/10/20, seed 0.

    python -m data.px4sih --build
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from sim.px4 import inject as inj

from .common import RAW, split_by_flight, write_processed
from .schema import CHANNEL_NAMES, harmonise
from .ulog_io import NEEDED_TOPICS, load_ulog, ulog_version
from .windowing import make_windows

DS = "px4sih"
BASE = RAW / "px4sih"
CHANNELS = CHANNEL_NAMES + inj.SYN_CHANNELS


def process_flight(f: dict) -> tuple[pd.DataFrame, dict]:
    path = BASE / "logs" / f"{f['flight_id']}.ulg"
    topics = load_ulog(path, NEEDED_TOPICS + ("vehicle_status", "vehicle_command"))
    status, cmd = topics.pop("vehicle_status"), topics.pop("vehicle_command", None)
    arm_us, disarm_us = inj.arming_window_us(status)
    rec = {"flight_id": f["flight_id"], "class": f["class"], "mode": None, "tau_us": None}
    if f["class"] == "sensor_dropout":
        got = inj.dropout_onset_us(cmd)
        if got is None:
            raise ValueError(f"{f['flight_id']}: dropout flight without logged failure injection")
        rec.update(mode="closed_loop", tau_us=got[0], sensor=got[1], planned_sensor=f["dropout_sensor"])
    elif f["class"] != "benign":
        rec.update(mode="synthetic" if f["class"] == "seal_tamper" else "post_hoc", tau_us=inj.onset_us(status, f["onset_frac"]))
    if f["class"] == "gps_spoofing":
        topics = inj.spoof_gps(topics, rec["tau_us"], f["spoof_mode"], f["spoof_v_ms"], f["spoof_step_m"], f["spoof_dir_deg"])
        rec.update({k: f[k] for k in ("spoof_mode", "spoof_v_ms", "spoof_step_m", "spoof_dir_deg")})
    frame = harmonise(topics)
    frame = inj.mask_channels(frame)
    t0 = int(frame["t_us"].iloc[0])
    tau_s = None if rec["tau_us"] is None else (rec["tau_us"] - t0) / 1e6
    rng = np.random.Generator(np.random.PCG64([0, f["depot"], int(f["flight_id"][-3:]), 7]))
    frame = inj.add_synthetic(frame, rng, tau_s, f.get("seal_temp_jump_c") if f["class"] == "seal_tamper" else None)
    if f["class"] == "replay":
        lag_s = f["replay_lag_frac"] * (disarm_us - arm_us) / 1e6
        frame = inj.replay(frame, tau_s, lag_s, CHANNEL_NAMES + ("syn_cargo_temp", "syn_cargo_hum", "syn_seal_ok"))
        rec["replay_lag_s"] = lag_s
    frame = inj.finalize_synthetic(frame)
    rec.update(tau_s_frame=tau_s, frame_t0_us=t0, arm_us=arm_us, disarm_us=disarm_us)
    return frame, rec


def build():
    plan = json.loads((BASE / "plan.json").read_text())
    wins, rows, failed = [], [], []
    (BASE / "injections").mkdir(parents=True, exist_ok=True)
    for f in plan["flights"]:
        if not (BASE / "logs" / f"{f['flight_id']}.ulg").exists():
            run = BASE / "runs" / f"{f['flight_id']}.json"
            failed.append({"flight_id": f["flight_id"], "reason": json.loads(run.read_text()).get("reason") if run.exists() else "not flown"})
            continue
        frame, rec = process_flight(f)
        (BASE / "injections" / f"{f['flight_id']}.json").write_text(json.dumps(rec, indent=1) + "\n")
        w = make_windows(frame, f["flight_id"], onset_s=rec["tau_s_frame"], channels=CHANNELS)
        wins.append(w)
        rows.append({"flight_id": f["flight_id"], "depot": f["depot"], "depot_name": f["depot_name"], "class": f["class"],
                     "flight_label": int(f["class"] != "benign"), "mode": rec["mode"], "template": f["template"],
                     "wind_ms": f["wind_ms"], "speed_ms": f["speed_ms"], "onset_s": rec["tau_s_frame"],
                     "duration_s": float(frame["t_s"].iloc[-1]), "n_windows": len(w),
                     "px4_version": ulog_version(BASE / "logs" / f"{f['flight_id']}.ulg")})
    windows = pd.concat(wins, ignore_index=True)
    flights = pd.DataFrame(rows)
    splits = {"train": [], "val": [], "test": []}
    for _, g in flights.groupby("depot"):
        s = split_by_flight(g, seed=0)
        for k in splits:
            splits[k] += s[k]
    splits = {k: sorted(v) for k, v in splits.items()}
    splits["method"] = "by flight within each depot (FL client), stratified by class, 70/10/20, seed 0"
    splits["failed_flights"] = [x["flight_id"] for x in failed]
    card = {
        "Dataset": "D2 PX4-SIH multi-depot fleet (ours), PX4 SIH-as-SITL quadrotor, " + plan["image"],
        "Licence": "ours; to be released CC BY 4.0",
        "Design": "5 depots x 40 flights; templates/wind/speed seeded (plan.json); depot = FL client",
        "Attacks": "gps_spoofing post-hoc; replay post-hoc; sensor_dropout closed-loop (PX4 failure injection); seal_tamper SYNTHETIC",
        "Masking policy": "EKF-coupled horizontal channels (" + ", ".join(inj.D2_MASKED_CHANNELS) + ") masked in ALL flights (post-hoc spoofing cannot update the EKF)",
        "Synthetic channels": ", ".join(inj.SYN_CHANNELS) + " (present in every flight; label as synthetic in every table)",
        "Failed flights": f"{len(failed)}: " + "; ".join(f"{x['flight_id']} ({x['reason']})" for x in failed[:10]),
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

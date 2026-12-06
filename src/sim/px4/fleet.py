"""D2: PX4-SIH multi-depot fleet generator (P03.3).

    python -m sim.px4.fleet --plan                 # write data/raw/px4sih/plan.json (deterministic)
    python -m sim.px4.fleet --run [--only d1f003]  # fly pending flights, one container at a time (resumable)

Design (phases/P03, A §5.2):
  * 5 depots (src/sim/px4/depots/*.env) x 40 flights = 200; depot = FL client.
  * Per flight, seeded with PCG64([seed, depot, flight]): mission template (out-and-back 1.5 km, L-shaped
    corridor, loiter-and-drop), wind regime |w| in {0, 3, 7} m/s with random direction (SIH_WIND_N/E),
    cruise speed U(7, 12) m/s, altitude U(30, 60) m, heading U(0, 360).
  * Class: benign with p = 0.5; otherwise one of {gps_spoofing, replay, sensor_dropout, seal_tamper} drawn from
    a per-depot dominant-attack mix (52 % dominant, 16 % each other; see depot_attack_mix) so depots are
    non-IID but every depot sees every class. Onset fraction U(0.2, 0.7) of the flight.
  * sensor_dropout is CLOSED-LOOP (PX4 failure injection, `<gps|baro|mag> off`, SYS_FAILURE_EN=1 in the image);
    its true onset is read from the log (vehicle_command MAV_CMD_INJECT_FAILURE). gps_spoofing, replay and
    seal_tamper are POST-HOC (src/sim/px4/inject.py) because SIH's `gps wrong` does not move the position.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "px4sih"
DEPOTS = Path(__file__).resolve().parent / "depots"
VERSION = dict(l.split("=", 1) for l in (Path(__file__).resolve().parent / "PX4_VERSION").read_text().splitlines()
               if "=" in l and not l.startswith("#"))
IMAGE = f"{VERSION['image']}@{VERSION['digest']}"
ATTACKS = ("gps_spoofing", "replay", "sensor_dropout", "seal_tamper")
TEMPLATES = ("out_and_back", "l_corridor", "loiter_drop")
WINDS = (0.0, 3.0, 7.0)
SPEED_FACTOR = 6
SDLOG_PROFILE = 3  # bit0 default set + bit1 estimator replay (EKF2 full rate)
N_PER_DEPOT = 40


def read_env(p: Path) -> dict:
    return dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l and not l.startswith("#"))


def depots() -> list[dict]:
    return [read_env(p) for p in sorted(DEPOTS.glob("depot*.env"))]


def depot_attack_mix(depot: int, dominant_share: float = 0.52) -> np.ndarray:
    """Non-IID but complete attack mix: dominant attack (depot-1) % 4 gets 52 %, each other attack 16 %.

    Dirichlet(alpha=1) (the CSDE v1 style) left some attack classes almost empty at 200 flights, so a
    deterministic dominant-attack mix is used instead (decision logged 2026-12-01, approved at CP2).
    """
    mix = np.full(len(ATTACKS), (1.0 - dominant_share) / (len(ATTACKS) - 1))
    mix[(depot - 1) % len(ATTACKS)] = dominant_share
    return mix


def plan(seed: int = 0) -> list[dict]:
    flights = []
    for dep in depots():
        d = int(dep["DEPOT_ID"])
        mix = depot_attack_mix(d)
        for k in range(N_PER_DEPOT):
            rng = np.random.Generator(np.random.PCG64([seed, d, k]))
            template = TEMPLATES[int(rng.integers(len(TEMPLATES)))]
            wind = WINDS[int(rng.integers(len(WINDS)))]
            wdir = float(rng.uniform(0, 2 * math.pi))
            f = {
                "flight_id": f"d{d}f{k:03d}", "depot": d, "depot_name": dep["DEPOT_NAME"],
                "home": [float(dep["HOME_LAT"]), float(dep["HOME_LON"]), float(dep["HOME_ALT"])],
                "template": template, "wind_ms": wind,
                "wind_n": round(wind * math.cos(wdir), 3), "wind_e": round(wind * math.sin(wdir), 3),
                "speed_ms": round(float(rng.uniform(7, 12)), 2), "alt_m": round(float(rng.uniform(30, 60)), 1),
                "heading_deg": round(float(rng.uniform(0, 360)), 1),
            }
            benign = rng.random() < 0.5
            f["class"] = "benign" if benign else ATTACKS[int(rng.choice(len(ATTACKS), p=mix))]
            f["onset_frac"] = round(float(rng.uniform(0.2, 0.7)), 4)
            if f["class"] == "gps_spoofing":
                f["spoof_mode"] = "stealthy" if rng.random() < 0.5 else "overt"
                f["spoof_v_ms"] = round(float(rng.uniform(0.3, 1.0)), 3)        # stealthy drift speed
                f["spoof_step_m"] = round(float(rng.uniform(30, 100)), 1)       # overt step
                f["spoof_dir_deg"] = round(float(rng.uniform(0, 360)), 1)
            elif f["class"] == "sensor_dropout":
                f["dropout_sensor"] = ("gps", "baro", "mag")[int(rng.integers(3))]
            elif f["class"] == "replay":
                f["replay_lag_frac"] = round(float(rng.uniform(0.1, 0.3)), 4)   # replayed segment starts this much earlier
            elif f["class"] == "seal_tamper":
                f["seal_temp_jump_c"] = round(float(rng.uniform(4, 12)), 2)
            flights.append(f)
    return flights


def _legs(f: dict) -> tuple[list[tuple[float, float, float]], float]:
    """(north_m, east_m, loiter_s) waypoints relative to home, and planned path length (m) incl. return."""
    th = math.radians(f["heading_deg"])
    u = (math.cos(th), math.sin(th))
    v = (-u[1], u[0])
    nan = float("nan")
    if f["template"] == "out_and_back":
        return [(750 * u[0], 750 * u[1], nan)], 1500.0
    if f["template"] == "l_corridor":
        a = (600 * u[0], 600 * u[1])
        b = (a[0] + 600 * v[0], a[1] + 600 * v[1])
        return [(a[0], a[1], nan), (b[0], b[1], nan)], 1200 + math.hypot(*b)
    return [(500 * u[0], 500 * u[1], nan), (500 * u[0], 500 * u[1], 30.0)], 1000.0  # loiter_drop


def expected_sim_s(f: dict) -> float:
    _, length = _legs(f)
    return length / f["speed_ms"] + 60.0 + (30.0 if f["template"] == "loiter_drop" else 0.0)


def _docker(*args, check=True, **kw):
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True, **kw)


async def _fly(f: dict, timeout_wall_s: float) -> dict:
    from .client import connect, fly_mission, inject, mission_item, offset, wait_ready
    v = await connect()
    try:
        lat0, lon0 = await wait_ready(v, expect_home=(f["home"][0], f["home"][1]))
        items = []
        for n, e, loiter in _legs(f)[0]:
            lat, lon = offset(lat0, lon0, n, e)
            alt = 15.0 if not math.isnan(loiter) else f["alt_m"]  # "drop": descend to 15 m and loiter
            items.append(mission_item(lat, lon, alt, f["speed_ms"], loiter))
        injected = {}

        async def on_tick(t_wall):
            if f["class"] == "sensor_dropout" and not injected:
                if t_wall * SPEED_FACTOR >= f["onset_frac"] * expected_sim_s(f):
                    await inject(v, f["dropout_sensor"], "off")
                    injected["wall_s"] = t_wall
        res = await fly_mission(v, items, timeout_wall_s, on_tick=on_tick)
        res["injected"] = injected or None
        return res
    finally:
        v.mavsdk.destroy()


def run_one(f: dict, timeout_wall_s: float = 240.0) -> dict:
    name = f"px4sih_{f['flight_id']}"
    _docker("rm", "-f", name, check=False)
    env = {"PX4_SIM_SPEED_FACTOR": SPEED_FACTOR, "PX4_PARAM_SDLOG_PROFILE": SDLOG_PROFILE,
           "PX4_PARAM_SIH_LOC_LAT0": f["home"][0], "PX4_PARAM_SIH_LOC_LON0": f["home"][1],
           "PX4_PARAM_SIH_LOC_H0": f["home"][2], "PX4_PARAM_SIH_WIND_N": f["wind_n"], "PX4_PARAM_SIH_WIND_E": f["wind_e"]}
    args = ["run", "-d", "--name", name, "--network", "host", "--memory", "1500m", "--cpus", "3"]
    for k, val in env.items():
        args += ["-e", f"{k}={val}"]
    rec = {"flight_id": f["flight_id"], "image": IMAGE, "env": env, "started": None, "status": "failed", "reason": None}
    t0 = time.monotonic()
    try:
        _docker(*args, IMAGE)
        res = asyncio.run(_fly(f, timeout_wall_s))
        rec.update(res)
        time.sleep(2.0)  # let the logger close the file after disarm
        logs = _docker("exec", name, "sh", "-c", "ls -t /root/.local/share/px4/rootfs/log/*/*.ulg").stdout.split()
        if not logs:
            raise RuntimeError("no .ulg produced")
        dest = OUT / "logs" / f"{f['flight_id']}.ulg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        _docker("cp", f"{name}:{logs[0]}", str(dest))
        rec.update(status="ok", ulog=str(dest.relative_to(ROOT)))
    except Exception as exc:  # recorded, flight retried on the next --run
        rec["reason"] = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        rec["wall_total_s"] = round(time.monotonic() - t0, 1)
        _docker("rm", "-f", name, check=False)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / f"{f['flight_id']}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "plan.json"
    if a.plan or not p.exists():
        p.write_text(json.dumps({"seed": a.seed, "image": IMAGE, "speed_factor": SPEED_FACTOR,
                                 "sdlog_profile": SDLOG_PROFILE, "flights": plan(a.seed)}, indent=1) + "\n")
        print(f"plan written: {p}")
    if a.run:
        flights = json.loads(p.read_text())["flights"]
        todo = [f for f in flights if (not a.only or f["flight_id"] in a.only)
                and not (OUT / "logs" / f"{f['flight_id']}.ulg").exists()]
        print(f"{len(todo)} flights to fly", flush=True)
        for i, f in enumerate(todo, 1):
            rec = run_one(f)
            print(f"[{i}/{len(todo)}] {f['flight_id']} {f['class']:<14} {rec['status']} "
                  f"{rec.get('wall_total_s')} s {rec.get('reason') or ''}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

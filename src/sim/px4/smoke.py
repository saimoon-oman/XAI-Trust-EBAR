"""P03.1 smoke test: one SIH quadrotor flight (arm, takeoff 20 m, 4-waypoint square, RTL/land).

Run with the PX4 SIH container already up (``--network host``):
    python -m sim.px4.smoke --side 60 --alt 20
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from .client import connect, fly_mission, mission_item, offset, wait_ready


async def run(side_m: float, alt_m: float, url: str, timeout_s: float) -> int:
    v = await connect(url)
    try:
        lat0, lon0 = await wait_ready(v)
        square = [(side_m, 0), (side_m, side_m), (0, side_m), (0, 0)]
        items = [mission_item(*offset(lat0, lon0, n, e), alt_m, 8.0) for n, e in square]
        res = await fly_mission(v, items, timeout_s)
        print(f"smoke flight completed: 4 waypoints, RTL, landed, disarmed (wall {res['wall_s']:.0f} s)")
        return 0
    finally:
        v.mavsdk.destroy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--side", type=float, default=60.0)
    ap.add_argument("--alt", type=float, default=20.0)
    ap.add_argument("--url", default="udpin://0.0.0.0:14540")
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    return asyncio.run(run(a.side, a.alt, a.url, a.timeout))


if __name__ == "__main__":
    sys.exit(main())

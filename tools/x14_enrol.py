"""X14a: enrol the device keys of one signed Caliper launch (docs/preregistration.md "X14").

    PYTHONPATH=src python tools/x14_enrol.py <rate> <rep>
UAV ids are those the Caliper workload uses (common.js): prefix = "<label>-w0", pool max(100, ceil(rate * 20)) slots
"<prefix>-u<i>" plus 50 spares "<prefix>-f<n>", for the warm-up and the measured label. Keys: device.derived_key.
Submitted by Org2 (regulator) in chunks of 250 entries.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from audit import device

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "chain" / "fabric_v2" / "probe"))
from client import FabricEbar  # noqa: E402

SPARES, CHUNK = 50, 250


def uav_ids(rate: int, rep: int) -> list[str]:
    out = []
    for label in (f"warm_signed_r{rate}_rep{rep}", f"signed_r{rate}_rep{rep}"):
        prefix = re.sub(r"[^A-Za-z0-9_-]", "_", f"{label}-w0")[:48]
        pool = max(100, math.ceil(rate * 20))
        out += [f"{prefix}-u{i}" for i in range(pool)] + [f"{prefix}-f{n}" for n in range(SPARES)]
    return out


def main(rate: int, rep: int) -> int:
    ids = uav_ids(rate, rep)
    entries = [{"uavId": u, "pubKey": device.public_hex(device.derived_key(u))} for u in ids]
    with FabricEbar() as fab:
        for i in range(0, len(entries), CHUNK):
            r = fab.submit("RegisterDevices", json.dumps(entries[i:i + CHUNK], sort_keys=True), org="org2")
            if not r.get("ok"):
                print(json.dumps(r)[:500])
                return 1
    print(f"enrolled {len(entries)} devices for signed r{rate} rep{rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]), int(sys.argv[2])))

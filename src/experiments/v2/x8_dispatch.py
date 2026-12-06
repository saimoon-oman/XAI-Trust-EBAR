"""X8 (exploratory diagnostic, docs/preregistration.md "X7-X8"): the P5 dispatch manifest on the live Fabric network.

    PYTHONPATH=src python -m experiments.v2.x8_dispatch <out_dir>     (network up, setup.json from setup_registry.py)

(a) UAV A: dispatch (window now .. now + 60 s, count 10), 7 EBARs submitted, last 3 dropped -> shortfall 3, counters gap-free
(b) UAV B: dispatch, all 10 submitted -> shortfall 0
(c) dispatch whose window started > 30 s ago -> LATE_DISPATCH
(d) dispatch overlapping UAV B's window -> OVERLAP
(e) dispatch submitted by Org2 -> MSP
Records carry random evidence digests with a correct hCtx against the registered model/config (as in E7).
"""
from __future__ import annotations

import json
import secrets
import sys
import time
from pathlib import Path

from audit.canon import htag

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "chain" / "fabric_v2" / "probe"))
from client import FabricEbar  # noqa: E402


def _record(S: dict, uav: str, ctr: int) -> dict:
    h_win, p_q = secrets.token_hex(32), secrets.randbelow(1_000_001)
    return {"v": 2, "uavId": uav, "ctr": ctr, "tsClient": int(time.time() * 1000), "p_q": p_q, "hWin": h_win,
            "modelId": S["modelId"], "round": S["round"], "aggId": S["aggId"], "cfgId": S["cfgId"], "hBg": S["hBg"],
            "hPhi": secrets.token_hex(32), "casPtr": secrets.token_hex(32),
            "hCtx": htag("ctx", {"modelId": S["modelId"], "cfgId": S["cfgId"], "hWin": h_win, "p_q": p_q})}


def _code(res: dict) -> str:
    if res.get("ok"):
        return "OK"
    msg = json.dumps(res)
    for c in ("LATE_DISPATCH", "OVERLAP", "MSP", "COUNT_TOO_LOW", "DUPLICATE", "SCHEMA"):
        if c in msg:
            return c
    return "ERROR"


def main(out: Path) -> int:
    S = json.loads((out / "setup.json").read_text())
    tag = secrets.token_hex(3)
    ua, ub = f"x8a-{tag}", f"x8b-{tag}"
    res: dict = {"uavA": ua, "uavB": ub}
    with FabricEbar() as fab:
        now = int(time.time() * 1000)
        win = {"startMs": now, "endMs": now + 60_000, "count": 10}
        res["dispatchA"] = _code(fab.submit("CommitDispatch", json.dumps(dict(win, missionId=f"mA-{tag}", uavId=ua))))
        res["dispatchB"] = _code(fab.submit("CommitDispatch", json.dumps(dict(win, missionId=f"mB-{tag}", uavId=ub))))
        res["recordsA"] = [_code(fab.record(_record(S, ua, c))) for c in range(1, 8)]      # last 3 dropped
        res["recordsB"] = [_code(fab.record(_record(S, ub, c))) for c in range(1, 11)]
        a = fab.evaluate("CheckMission", f"mA-{tag}")
        b = fab.evaluate("CheckMission", f"mB-{tag}")
        res["checkA"] = json.loads(a["result"]) if a.get("ok") else a
        res["checkB"] = json.loads(b["result"]) if b.get("ok") else b
        res["countersA"] = [r["ctr"] for r in fab.history(ua)]
        late = int(time.time() * 1000) - 31_000
        res["late"] = _code(fab.submit("CommitDispatch", json.dumps(
            {"missionId": f"mL-{tag}", "uavId": f"x8c-{tag}", "startMs": late, "endMs": late + 60_000, "count": 3})))
        res["overlap"] = _code(fab.submit("CommitDispatch", json.dumps(
            {"missionId": f"mO-{tag}", "uavId": ub, "startMs": now + 30_000, "endMs": now + 90_000, "count": 3})))
        res["from_org2"] = _code(fab.submit("CommitDispatch", json.dumps(
            {"missionId": f"mR-{tag}", "uavId": f"x8d-{tag}", "startMs": now + 120_000, "endMs": now + 180_000,
             "count": 3}), org="org2"))
    checks = {
        "a_shortfall_3_no_gap": res["checkA"] == {"expected": 10, "present": 7, "shortfall": 3}
        and res["countersA"] == list(range(1, 8)) and all(c == "OK" for c in res["recordsA"]),
        "b_complete": res["checkB"] == {"expected": 10, "present": 10, "shortfall": 0},
        "c_late": res["late"] == "LATE_DISPATCH",
        "d_overlap": res["overlap"] == "OVERLAP",
        "e_msp": res["from_org2"] == "MSP",
    }
    res["checks"], res["pass"] = checks, all(checks.values())
    (out / "x8_dispatch.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"checks": checks, "pass": res["pass"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))

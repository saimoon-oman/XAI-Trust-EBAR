"""X14b (exploratory diagnostic, docs/preregistration.md "X14"): UAV-signed inputs on the live Fabric network.

    PYTHONPATH=src python -m experiments.v2.x14_signed <out_dir>     (network up, setup.json from setup_registry.py)

Enrol UAV A (Org2). (a) signed record of A -> OK; (b) hWin swapped (hCtx recomputed), A's signature kept -> BAD_SIG;
(c) A's next record without sigDev -> SIG_MISSING; (d) RegisterDevices from Org1 -> MSP; (e) signature of (a) reused on
counter + 1 -> BAD_SIG; (f) signed record of a UAV that is not enrolled -> UNREGISTERED_DEVICE.
"""
from __future__ import annotations

import json
import secrets
import sys
from pathlib import Path

from audit import device
from audit.canon import htag
from experiments.v2.x8_dispatch import _record

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "chain" / "fabric_v2" / "probe"))
from client import FabricEbar  # noqa: E402

CODES = ("UNREGISTERED_DEVICE", "SIG_MISSING", "BAD_SIG", "MSP", "DUPLICATE", "SCHEMA", "BAD_COUNTER", "BAD_HCTX")


def _code(res: dict) -> str:
    if res.get("ok"):
        return "OK"
    msg = json.dumps(res)
    return next((c for c in CODES if c in msg), "ERROR")


def main(out: Path) -> int:
    S = json.loads((out / "setup.json").read_text())
    tag = secrets.token_hex(3)
    ua, uf = f"x14a-{tag}", f"x14f-{tag}"
    ka = device.derived_key(ua)
    res: dict = {"uavA": ua, "uavF": uf}
    with FabricEbar() as fab:
        res["enrolA"] = _code(fab.submit("RegisterDevices", json.dumps([{"uavId": ua, "pubKey": device.public_hex(ka)}]), org="org2"))
        s1 = device.sign(_record(S, ua, 1), ka)
        res["a_signed"] = _code(fab.record(s1))
        r2 = _record(S, ua, 2)
        bad_win = dict(device.sign(r2, ka), hWin=secrets.token_hex(32))
        bad_win["hCtx"] = htag("ctx", {"modelId": S["modelId"], "cfgId": S["cfgId"], "hWin": bad_win["hWin"], "p_q": bad_win["p_q"]})
        res["b_swapped_window"] = _code(fab.record(bad_win))
        res["c_unsigned"] = _code(fab.record(_record(S, ua, 2)))
        res["d_enrol_by_org1"] = _code(fab.submit("RegisterDevices", json.dumps(
            [{"uavId": f"x14d-{tag}", "pubKey": device.public_hex(device.derived_key(f"x14d-{tag}"))}]), org="org1"))
        res["e_reused_sig"] = _code(fab.record(dict(_record(S, ua, 2), sigDev=s1["sigDev"])))
        res["f_unenrolled"] = _code(fab.record(device.sign(_record(S, uf, 1), device.derived_key(uf))))
        res["countersA"] = [r["ctr"] for r in fab.history(ua)]
    checks = {"a_ok": res["enrolA"] == "OK" and res["a_signed"] == "OK",
              "b_bad_sig": res["b_swapped_window"] == "BAD_SIG",
              "c_sig_missing": res["c_unsigned"] == "SIG_MISSING",
              "d_msp": res["d_enrol_by_org1"] == "MSP",
              "e_bad_sig": res["e_reused_sig"] == "BAD_SIG",
              "f_unregistered": res["f_unenrolled"] == "UNREGISTERED_DEVICE"}
    res["checks"], res["pass"] = checks, all(checks.values()) and res["countersA"] == [1]
    (out / "x14_signed.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"checks": checks, "pass": res["pass"]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))

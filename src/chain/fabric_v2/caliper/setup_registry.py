"""Register the E7 model and explainer config on the running network and write setup.json (P09.1).

Uses the E2 model entry (results/v2/raw/e2_rap/registry.json) and its explainer config with a fresh validity
window (now - 1 day .. now + 30 days; the E2 window has expired). Org2 registers the config, Org1 the model.
    PYTHONPATH=src python src/chain/fabric_v2/caliper/setup_registry.py <out_dir>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from audit import ebar

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src" / "chain" / "fabric_v2" / "probe"))
from client import FabricEbar  # noqa: E402


def main(out: Path) -> int:
    reg = json.loads((ROOT / "results/v2/raw/e2_rap/registry.json").read_text())
    (mid, model), = reg["models"].items()
    (_, cfg0), = reg["cfgs"].items()
    now = int(time.time() * 1000)
    cfg = ebar.explainer_config(M=cfg0["M"], h_bg=cfg0["hBg"], lib_hash=cfg0["libHash"],
                                valid_from_ms=now - 86_400_000, valid_to_ms=now + 30 * 86_400_000)
    entry = {k: v for k, v in model.items() if k != "active"}
    with FabricEbar() as fab:
        r1 = fab.register_cfg(cfg)
        r2 = fab.register_model(entry)
    # X13 layout B (SmartBFT across regions): the gateway can report a committed transaction as failed ("request
    # already processed" from remote orderers); a retry then finds the identical model already registered.
    if not r2["ok"] and r2.get("code") == "DUPLICATE":
        r2 = dict(r2, ok=True, note="identical model already registered")
    if not (r1["ok"] and r2["ok"]):
        print(json.dumps({"cfg": r1, "model": r2})[:1000])
        return 1
    setup = {"modelId": mid, "round": model["round"], "aggId": model["aggId"], "cfgId": ebar.cfg_id(cfg),
             "hBg": cfg["hBg"], "cfg": cfg, "registered_ms": now}
    out.mkdir(parents=True, exist_ok=True)
    (out / "setup.json").write_text(json.dumps(setup, indent=1) + "\n")
    print("registered", setup["cfgId"][:12], mid[:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))

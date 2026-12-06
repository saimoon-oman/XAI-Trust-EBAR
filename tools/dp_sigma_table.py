"""P10.1: noise multiplier per target epsilon for E9 (25 rounds, full participation, delta = 1/150, K = 15, f_hat = 3,
C = 3.59) and the resulting noise std on the aggregate per aggregator -> results/v2/raw/p10/dp_sigma_table.json.
    python tools/dp_sigma_table.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from privacy.dpfedavg import epsilon, sensitivity, sigma_for  # noqa: E402

T, DELTA, K, F, C = 25, 1 / 150, 15, 3, 3.59
rows = []
for eps in (8.0, 4.0, 2.0, 1.0):
    s = sigma_for(eps, T, DELTA)
    rows.append({"eps_target": eps, "sigma": s, "eps_achieved": epsilon(s, T, DELTA),
                 "noise_std": {a: s * sensitivity(a, K, F, C) for a in ("fedavg", "trimmed_mean", "krum")}})
out = ROOT / "results/v2/raw/p10/dp_sigma_table.json"
out.write_text(json.dumps({"rounds": T, "delta": DELTA, "K": K, "f_hat": F, "clip": C,
                           "sensitivity": {a: sensitivity(a, K, F, C) for a in ("fedavg", "trimmed_mean", "krum")},
                           "rows": rows}, indent=1) + "\n")
for r in rows:
    print(r["eps_target"], round(r["sigma"], 3), {k: round(v, 3) for k, v in r["noise_std"].items()})

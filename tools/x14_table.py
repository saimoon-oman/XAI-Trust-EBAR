"""X14a (exploratory): cost of UAV-signed inputs (record vs signed). Builds results/v2/tables/x14_signed.csv (per measured round)
and results/v2/tables/summary_x14.csv (per orderer x mode x rate: median over the 3 repetitions, with min and max).

Copy of tools/x7_table.py. Same definitions as tools/e7_table.py: submit->commit latency of committed tx (workload-side timing), fail_rate =
failed / submitted, bytes_per_decision = mean over the 3 peers of ledger growth (du -sb ledgersData) during the Caliper
launch / committed tx of that launch (warm-up included, it also commits). Each launch holds one mode at one rate.
    python tools/x14_table.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
X7 = ROOT / "results" / "v2" / "ledger" / "x14"
TAB = ROOT / "results" / "v2" / "tables"
DIR = re.compile(r"^(record|signed)_r(\d+)_rep(\d+)$")


def ledger(f: Path) -> float:
    vals = [int(l.split()[1]) for l in f.read_text().splitlines() if len(l.split()) == 2]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> int:
    rows = []
    for orderer in ("raft4", "bft"):
        for d in sorted((X7 / orderer).glob("*_r*_rep*")):
            m = DIR.match(d.name)
            if not m or not (d / "lat").exists():
                continue
            mode, rate, rep = m.group(1), int(m.group(2)), int(m.group(3))
            lat = {f.name.split(".w")[0]: [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
                   for f in sorted((d / "lat").glob("*.lat.jsonl"))}
            committed_all = sum(x["ok"] for L in lat.values() for x in L)
            growth = ledger(d / "ledger_after.txt") - ledger(d / "ledger_before.txt")
            L = lat.get(d.name, [])
            ok = [x for x in L if x["ok"]]
            ms = np.array([x["ms"] for x in ok], float)
            t0, t1 = (min(x["t"] for x in L) / 1000, max(x["t"] for x in L) / 1000) if L else (np.nan, np.nan)
            rows.append({"orderer": orderer, "mode": mode, "offered": rate, "rep": rep,
                         "submitted": len(L), "committed": len(ok), "fail_rate": 1 - len(ok) / len(L) if L else np.nan,
                         "achieved_tps": len(ok) / (t1 - t0) if L and t1 > t0 else np.nan,
                         "p50": np.percentile(ms, 50) if len(ms) else np.nan,
                         "p95": np.percentile(ms, 95) if len(ms) else np.nan,
                         "p99": np.percentile(ms, 99) if len(ms) else np.nan,
                         "bytes_per_decision": growth / committed_all if committed_all else np.nan})
    df = pd.DataFrame(rows).sort_values(["orderer", "mode", "offered", "rep"])
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "x14_signed.csv", index=False)
    agg = []
    for (o, mo, r), g in df.groupby(["orderer", "mode", "offered"]):
        row = {"orderer": o, "mode": mo, "offered": r, "reps": len(g), "fail_rate_max": g.fail_rate.max()}
        for c in ("p50", "p95", "p99", "bytes_per_decision", "achieved_tps"):
            row[c] = g[c].median()
            row[c + "_min"], row[c + "_max"] = g[c].min(), g[c].max()
        agg.append(row)
    s = pd.DataFrame(agg)
    s.to_csv(TAB / "summary_x14.csv", index=False)
    print(s[["orderer", "mode", "offered", "reps", "fail_rate_max", "p50", "p95", "p99", "bytes_per_decision"]].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

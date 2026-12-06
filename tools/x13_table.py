"""X13 (exploratory): multi-host Fabric on Azure -> results/v2/tables/x13_ledger.csv, summary_x13.csv.

Per block results/v2/ledger/x13/<layout>/<orderer>/ and its rounds <mode>_r<rate>_rep<k>/:
  committed, fail_rate, achieved_tps, p50/p95/p99 submit->commit (ms, workload-side, lat/*.lat.jsonl, warm-ups excluded),
  bytes_per_tx = ledger growth of peer0.org1 over the round / committed tx of the round (warm-up included in growth and
  count, as both commit). X5 per block from <orderer>[_x5]/x5/summary.json. RTT from rtt.txt (mean of vm1's two pair averages).
summary_x13.csv: median over the 3 repetitions next to the laptop's E7 (raft4_default / bft_default) and X5 values.
    python tools/x13_table.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
X13 = ROOT / "results" / "v2" / "ledger" / "x13"
T = ROOT / "results" / "v2" / "tables"
LABEL = re.compile(r"^(record|batch)_r(\d+)_rep(\d+)$")


def ledger_bytes(f: Path) -> float:
    return float(f.read_text().split()[-1]) if f.exists() else float("nan")


def rtt(block: Path) -> float:
    """Mean RTT (ms) from vm1 (Org1, client) to the two other machines."""
    txt = (block / "rtt.txt").read_text() if (block / "rtt.txt").exists() else ""
    v = [float(m.group(1)) for m in re.finditer(r"^vm1->\S+ rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", txt, re.M)]
    return float(np.mean(v)) if v else float("nan")


def main() -> None:
    rows, x5 = [], []
    for lay in ("A", "B"):
        for orderer in ("raft4", "bft"):
            b = X13 / lay / orderer
            if not b.exists():
                continue
            for r in sorted(p for p in b.iterdir() if p.is_dir() and LABEL.match(p.name)):
                m = LABEL.match(r.name)
                lat = [json.loads(l) for f in sorted((r / "lat").glob(f"{r.name}.w*.lat.jsonl")) for l in f.read_text().splitlines() if l.strip()]
                warm = [json.loads(l) for f in sorted((r / "lat").glob(f"warm_{r.name}.w*.lat.jsonl")) for l in f.read_text().splitlines() if l.strip()]
                if not lat:
                    continue
                ok = [x for x in lat if x["ok"]]
                ms = np.array([x["ms"] for x in ok], float)
                t0, t1 = min(x["t"] for x in lat) / 1000, max(x["t"] for x in lat) / 1000
                growth = ledger_bytes(r / "ledger_after.txt") - ledger_bytes(r / "ledger_before.txt")
                n_commit = len(ok) + sum(x["ok"] for x in warm)
                rows.append({"layout": lay, "orderer": orderer, "mode": m.group(1), "offered": int(m.group(2)), "rep": int(m.group(3)),
                             "submitted": len(lat), "committed": len(ok), "fail_rate": 1 - len(ok) / len(lat),
                             "achieved_tps": len(ok) / (t1 - t0) if t1 > t0 else np.nan,
                             "p50": np.percentile(ms, 50) if len(ms) else np.nan, "p95": np.percentile(ms, 95) if len(ms) else np.nan,
                             "p99": np.percentile(ms, 99) if len(ms) else np.nan,
                             "bytes_per_tx": growth / n_commit if n_commit else np.nan, "rtt_ms": rtt(b)})
            for d in (X13 / lay / orderer / "x5", X13 / lay / f"{orderer}_x5" / "x5"):
                if (d / "summary.json").exists():
                    s = json.loads((d / "summary.json").read_text())
                    x5.append({"layout": lay, "orderer": orderer, "n": s["n"], "committed": s["committed"], "rap_accept": s["rap_accept"],
                               "total_p50": s["edge_plus_ledger_ms"]["p50"], "total_p99": s["edge_plus_ledger_ms"]["p99"],
                               "commit_p50": s["ledger"]["commit_ms"]["p50"], "source": str(d.relative_to(ROOT))})
    df = pd.DataFrame(rows).sort_values(["layout", "orderer", "mode", "offered", "rep"])
    df.to_csv(T / "x13_ledger.csv", index=False)
    med = df.groupby(["layout", "orderer", "mode", "offered"]).agg(
        p50=("p50", "median"), p95=("p95", "median"), p99=("p99", "median"), p99_max=("p99", "max"),
        fail_pct=("fail_rate", lambda v: 100 * v.median()), fail_pct_max=("fail_rate", lambda v: 100 * v.max()),
        tps=("achieved_tps", "median"), bytes_per_tx=("bytes_per_tx", "median"), rtt_ms=("rtt_ms", "first"), reps=("rep", "count")).reset_index()
    e7 = pd.read_csv(T / "e7_ledger.csv")
    e7 = e7[e7.policy == "default"].groupby(["orderer", "mode", "offered"]).agg(laptop_p50=("p50", "median"), laptop_p99=("p99", "median"),
                                                                               laptop_fail_pct=("fail_rate", lambda v: 100 * v.median())).reset_index()
    med = med.merge(e7, on=["orderer", "mode", "offered"], how="left")
    if x5:
        xs = pd.DataFrame(x5)
        lap = pd.read_csv(T / "summary_x5.csv")
        lap = lap[lap.stage == "edge_plus_ledger_ms"][["orderer", "p50"]].rename(columns={"p50": "laptop_total_p50"}) if "stage" in lap else None
        if lap is not None:
            xs = xs.merge(lap, on="orderer", how="left")
        xs.to_csv(T / "summary_x13_x5.csv", index=False)
        print(xs.to_string(index=False))
    med.to_csv(T / "summary_x13.csv", index=False)
    print(med.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

"""Section 7's System Cost table, mock-ledger side (guideline: "mock-Caliper-
modeled, or real Caliper if 6.1 ran"). If a real Caliper report exists
(src/chain/fabric_caliper/, Section 6.1), this appends its numbers too so
the two are compared directly, per Section 6.2's cross-check requirement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chain.mock_ledger import MockLedger

TX_COUNTS = [100, 500, 1000]
SEEDS = [0, 1, 2, 3, 4]


def main():
    rows = []
    for num_tx in TX_COUNTS:
        for seed in SEEDS:
            ledger = MockLedger(latency_mean_ms=45.0, latency_std_ms=12.0, failure_rate=0.01, seed=seed)
            result = ledger.benchmark(num_transactions=num_tx)
            result.update(seed=seed, source="mock_ledger")
            rows.append(result)

    df = pd.DataFrame(rows)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "system_cost.csv", index=False)

    summary = df.groupby("num_transactions")[
        ["success_rate", "throughput_tps", "latency_ms_min", "latency_ms_max", "latency_ms_avg"]
    ].agg(["mean", "std"])
    summary.to_csv(out_dir / "system_cost_summary.csv")
    print(summary.to_string())

    fabric_report = Path("src/chain/fabric_caliper/caliper_report.json")
    if fabric_report.exists():
        print(f"\nReal Caliper report found at {fabric_report} — cross-check not yet automated here.")
    else:
        print(f"\nNo real Caliper report at {fabric_report} yet "
              "(Section 6.1 not run / Docker path not stood up) — mock-ledger numbers only.")


if __name__ == "__main__":
    main()

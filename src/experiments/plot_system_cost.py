"""Section 8.3 figure: system-cost bar chart comparing the mock ledger
against the real Hyperledger Fabric + Caliper measurements (the guideline
Section 6.2 cross-check, visualized).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    mock_path = Path("results/tables/system_cost_summary.csv")
    real_path = Path("results/tables/system_cost_real_fabric.csv")
    if not mock_path.exists() or not real_path.exists():
        raise SystemExit("Run run_system_cost_benchmark.py and the Caliper benchmark first.")

    mock_df = pd.read_csv(mock_path, header=[0, 1], index_col=0)
    real_df = pd.read_csv(real_path)

    mock_tps = mock_df[("throughput_tps", "mean")]
    mock_latency = mock_df[("latency_ms_avg", "mean")]

    real_tps = real_df.set_index("label")["throughput_tps"]
    real_latency_s = real_df.set_index("label")["avg_latency_s"] * 1000  # to ms

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    ax1.bar([f"mock\n(n={n})" for n in mock_tps.index], mock_tps.values, color="#4C72B0", label="mock ledger")
    ax1.bar(list(real_tps.index), real_tps.values, color="#DD8452", label="real Fabric+Caliper")
    ax1.set_ylabel("Throughput (TPS)")
    ax1.set_title("Throughput: mock vs. real Fabric")
    ax1.tick_params(axis="x", rotation=30)
    ax1.set_yscale("log")
    ax1.legend(fontsize=8)

    ax2.bar([f"mock\n(n={n})" for n in mock_latency.index], mock_latency.values, color="#4C72B0")
    ax2.bar(list(real_latency_s.index), real_latency_s.values, color="#DD8452")
    ax2.set_ylabel("Avg latency (ms)")
    ax2.set_title("Latency: mock vs. real Fabric")
    ax2.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "system_cost_comparison.png", dpi=150)
    print(f"Saved {out_dir / 'system_cost_comparison.png'}")


if __name__ == "__main__":
    main()

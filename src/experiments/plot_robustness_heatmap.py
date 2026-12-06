"""Section 8.3 figure: robustness heatmap (aggregator x Byzantine ratio x
cohort size -> F1). Reads results/tables/robustness_sweep.csv, produced by
run_byzantine_sweep.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    sweep_path = Path("results/tables/robustness_sweep.csv")
    if not sweep_path.exists():
        raise SystemExit(f"{sweep_path} not found — run run_byzantine_sweep.py first.")

    df = pd.read_csv(sweep_path)
    aggregators = sorted(df["aggregator"].unique())
    byz_ratios = sorted(df["byzantine_ratio"].unique())
    cohort_sizes = sorted(df["cohort_size"].unique())

    fig, axes = plt.subplots(1, len(aggregators), figsize=(5 * len(aggregators), 4.2), sharey=True)
    if len(aggregators) == 1:
        axes = [axes]

    for ax, aggregator in zip(axes, aggregators):
        sub = df[df["aggregator"] == aggregator]
        grid = sub.groupby(["byzantine_ratio", "cohort_size"])["f1"].mean().unstack("cohort_size")
        grid = grid.reindex(index=byz_ratios, columns=cohort_sizes)
        im = ax.imshow(grid.values, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(cohort_sizes)))
        ax.set_xticklabels(cohort_sizes)
        ax.set_yticks(range(len(byz_ratios)))
        ax.set_yticklabels([f"{r:.0%}" for r in byz_ratios])
        ax.set_xlabel("Cohort size (depots)")
        ax.set_title(aggregator)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                val = grid.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            color="white" if val < 0.6 else "black", fontsize=9)
    axes[0].set_ylabel("Byzantine client ratio")
    fig.colorbar(im, ax=axes, label="Detection F1", shrink=0.85)
    fig.suptitle("Robustness sweep: Detection F1 by aggregator x Byzantine ratio x cohort size")

    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "robustness_heatmap.png", dpi=150, bbox_inches="tight")
    print(f"Saved {out_dir / 'robustness_heatmap.png'}")


if __name__ == "__main__":
    main()

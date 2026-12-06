"""Section 5.2.1: the cohort-size threshold curve — at what cohort size
(5, 8, 10, 15) does trimmed-mean start to outperform plain FedAvg under
Byzantine attack, if at all? This reuses run_byzantine_sweep.py's full
grid output (results/tables/robustness_sweep.csv) rather than re-running
the same FL grid twice; it only adds the analysis/plot this specific
question needs. Run run_byzantine_sweep.py first.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def main():
    sweep_path = Path("results/tables/robustness_sweep.csv")
    if not sweep_path.exists():
        raise SystemExit(f"{sweep_path} not found — run run_byzantine_sweep.py first.")

    df = pd.read_csv(sweep_path)
    df = df[df["byzantine_ratio"] > 0]  # threshold curve is about attack conditions only

    summary = (df.groupby(["cohort_size", "byzantine_ratio", "aggregator"])["f1"]
               .agg(["mean", "std"]).reset_index())
    pivot = summary.pivot_table(index=["cohort_size", "byzantine_ratio"], columns="aggregator", values="mean")
    pivot["trimmed_mean_minus_fedavg"] = pivot.get("trimmed_mean", float("nan")) - pivot.get("fedavg", float("nan"))
    pivot = pivot.reset_index()

    out_dir = Path("results/tables")
    pivot.to_csv(out_dir / "cohort_size_threshold_curve.csv", index=False)
    print(pivot.to_string())

    threshold_rows = pivot[pivot["trimmed_mean_minus_fedavg"] > 0]
    if len(threshold_rows) == 0:
        print("\nFinding: trimmed-mean does not outperform FedAvg at any tested "
              "(cohort_size, byzantine_ratio) combination in this grid — a genuine "
              "negative result, reported as-is per guideline Section 5.1.")
    else:
        min_cohort = threshold_rows["cohort_size"].min()
        print(f"\nFinding: trimmed-mean first outperforms FedAvg at cohort_size={min_cohort} "
              f"(see rows above where trimmed_mean_minus_fedavg > 0).")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for aggregator in df["aggregator"].unique():
            sub = summary[summary["aggregator"] == aggregator]
            for byz_ratio in sorted(sub["byzantine_ratio"].unique()):
                sub2 = sub[sub["byzantine_ratio"] == byz_ratio].sort_values("cohort_size")
                ax.plot(sub2["cohort_size"], sub2["mean"], marker="o",
                        label=f"{aggregator} (byz={byz_ratio:.0%})", alpha=0.8)
        ax.set_xlabel("Cohort size (depots)")
        ax.set_ylabel("Detection F1")
        ax.set_title("Cohort-size threshold curve")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig_dir = Path("results/figures")
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "cohort_size_threshold_curve.png", dpi=150)
        print(f"Saved figure to {fig_dir / 'cohort_size_threshold_curve.png'}")
    except ImportError:
        print("matplotlib not available; skipped figure generation.")


if __name__ == "__main__":
    main()

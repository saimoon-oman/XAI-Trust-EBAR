"""Trim-ratio tuning sweep (guideline Section 10, checklist item 7 /
repo-tree `tune_trimmed_mean.py`): at fixed (cohort_size, byzantine_ratio)
operating points, sweep the trimmed-mean aggregator's trim_ratio to see
which value is actually best — informs the fixed TRIM_RATIO used in the
main robustness grid (run_byzantine_sweep.py currently fixes it at 0.25;
this script checks whether that choice is reasonable rather than assumed).

Run with single-threaded BLAS, same reason as run_byzantine_sweep.py:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 \\
      src/experiments/tune_trimmed_mean.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl.orchestrator import FLOrchestrator
from run_byzantine_sweep import ROUNDS, LOCAL_EPOCHS, LR, BATCH_SIZE, build_cohort
from telemetry_gen import FEATURE_COLUMNS
from utils.data_split import flight_level_split, partition_by_depot

TRIM_RATIOS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4]
OPERATING_POINTS = [  # (cohort_size, byzantine_ratio)
    (10, 0.2), (10, 0.3), (15, 0.2), (15, 0.3),
]
SEEDS = [0, 1, 2, 3, 4]


def main():
    df = pd.read_csv("data/synthetic/telemetry.csv")
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)
    depot_partitions = partition_by_depot(train_df, FEATURE_COLUMNS)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=float)

    rows = []
    configs = list(itertools.product(OPERATING_POINTS, TRIM_RATIOS, SEEDS))
    for i, ((cohort_size, byz_ratio), trim_ratio, seed) in enumerate(configs):
        clients, num_byzantine = build_cohort(depot_partitions, cohort_size, byz_ratio, seed)
        orch = FLOrchestrator(clients, input_dim=len(FEATURE_COLUMNS), hidden_dims=(64, 32),
                               aggregator="trimmed_mean", trim_ratio=trim_ratio, seed=seed)

        def eval_fn(model):
            return {"f1": f1_score(y_test, model.predict(X_test), zero_division=0)}

        history = orch.run(rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, lr=LR, batch_size=BATCH_SIZE, eval_fn=eval_fn)
        final_f1 = history["metrics"][-1]["f1"]
        rows.append({"cohort_size": cohort_size, "byzantine_ratio": byz_ratio, "trim_ratio": trim_ratio,
                      "seed": seed, "num_byzantine": num_byzantine, "f1": final_f1})
        if (i + 1) % 20 == 0 or (i + 1) == len(configs):
            print(f"[{i+1}/{len(configs)}] {rows[-1]}")

    results_df = pd.DataFrame(rows)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "trim_ratio_tuning.csv", index=False)

    summary = (results_df.groupby(["cohort_size", "byzantine_ratio", "trim_ratio"])["f1"]
               .agg(["mean", "std"]).reset_index())
    summary.to_csv(out_dir / "trim_ratio_tuning_summary.csv", index=False)
    print(summary.to_string())

    best = summary.loc[summary.groupby(["cohort_size", "byzantine_ratio"])["mean"].idxmax()]
    print("\nBest trim_ratio per operating point:")
    print(best.to_string())

    Path("results/raw_logs/trim_ratio_tuning.json").write_text(json.dumps({
        "trim_ratios": TRIM_RATIOS, "operating_points": OPERATING_POINTS, "seeds": SEEDS,
    }, indent=2))


if __name__ == "__main__":
    main()

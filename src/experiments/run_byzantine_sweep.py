"""Section 5.2.2: the core Byzantine-ratio x aggregator x cohort-size
robustness grid. No result here is assumed in advance (Section 5.1) —
whatever pattern the grid shows, including trimmed-mean underperforming
plain FedAvg at small cohorts, is reported as-is.

Grid: byzantine_ratio in {0, 0.1, 0.2, 0.3} x aggregator in
{fedavg, krum, trimmed_mean} x cohort_size in {5, 8, 10, 15} x seed in
{0..4} (>=5 seeds, per the guideline's mandatory multi-seed rule).

Depots are the natural non-IID FL clients (each has its own attack-type
prevalence and benign flight-profile, from telemetry_gen.py). For a given
cohort size, `cohort_size` of the 15 available depots are sampled per
seed; a `byzantine_ratio` fraction of the sampled cohort is marked
Byzantine, alternating between the two implemented attack families
(label_flip, model_poison) across the Byzantine clients.

Krum is given the true Byzantine count as its `f` parameter — the
standard assumption in the Byzantine-FL robustness literature that the
defender knows (or upper-bounds) the fraction of adversarial clients.

Run with single-threaded BLAS (see README) — many small matmuls otherwise
suffer severe thread-pool overhead under WSL2:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 \\
      src/experiments/run_byzantine_sweep.py
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl.client import FLClient
from fl.orchestrator import FLOrchestrator
from telemetry_gen import FEATURE_COLUMNS
from utils.data_split import flight_level_split, partition_by_depot

BYZANTINE_RATIOS = [0.0, 0.1, 0.2, 0.3]
AGGREGATORS = ["fedavg", "krum", "trimmed_mean"]
COHORT_SIZES = [5, 8, 10, 15]
SEEDS = [0, 1, 2, 3, 4]
TRIM_RATIO = 0.25  # fixed for the main grid; see tune_trimmed_mean.py for sensitivity
ROUNDS = 25
LOCAL_EPOCHS = 2
LR = 5e-3
BATCH_SIZE = 32
ATTACK_TYPES_CYCLE = ["label_flip", "model_poison"]
# Realistic depot-scale FL clients don't each hold thousands of flights of
# local data; capping keeps the grid tractable under from-scratch NumPy too
# (see log.md's WSL2/BLAS-threading note for why this matters at all).
MAX_CLIENT_ROWS = 1000


def build_cohort(depot_partitions: dict, cohort_size: int, byzantine_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    all_depots = sorted(depot_partitions.keys())
    chosen = rng.choice(all_depots, size=cohort_size, replace=False)
    num_byzantine = int(round(byzantine_ratio * cohort_size))
    byzantine_ids = set(rng.choice(chosen, size=num_byzantine, replace=False)) if num_byzantine > 0 else set()

    clients = []
    for i, depot_id in enumerate(chosen):
        X, y = depot_partitions[depot_id]
        if len(y) > MAX_CLIENT_ROWS:
            idx = rng.choice(len(y), size=MAX_CLIENT_ROWS, replace=False)
            X, y = X[idx], y[idx]
        is_byz = depot_id in byzantine_ids
        attack_type = ATTACK_TYPES_CYCLE[i % 2] if is_byz else "none"
        clients.append(FLClient(client_id=int(depot_id), X=X, y=y, input_dim=len(FEATURE_COLUMNS),
                                 hidden_dims=(64, 32), is_byzantine=is_byz, attack_type=attack_type,
                                 seed=seed))
    return clients, num_byzantine


def run_one(depot_partitions, cohort_size, byzantine_ratio, aggregator, seed, X_test, y_test) -> dict:
    clients, num_byzantine = build_cohort(depot_partitions, cohort_size, byzantine_ratio, seed)
    orch = FLOrchestrator(clients, input_dim=len(FEATURE_COLUMNS), hidden_dims=(64, 32),
                           aggregator=aggregator, num_byzantine=num_byzantine, trim_ratio=TRIM_RATIO, seed=seed)

    def eval_fn(model):
        preds = model.predict(X_test)
        return {"f1": f1_score(y_test, preds, zero_division=0)}

    try:
        history = orch.run(rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, lr=LR, batch_size=BATCH_SIZE, eval_fn=eval_fn)
        final_f1 = history["metrics"][-1]["f1"]
        status = "ok"
    except ValueError as e:
        # Krum can raise if n - f - 2 < 1 for this (cohort_size, byzantine_ratio) combo.
        final_f1 = float("nan")
        status = f"error: {e}"

    return {
        "cohort_size": cohort_size, "byzantine_ratio": byzantine_ratio, "aggregator": aggregator,
        "seed": seed, "num_byzantine": num_byzantine, "f1": final_f1, "status": status,
    }


def main():
    df = pd.read_csv("data/synthetic/telemetry.csv")
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)
    depot_partitions = partition_by_depot(train_df, FEATURE_COLUMNS)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=float)

    rows = []
    configs = list(itertools.product(COHORT_SIZES, BYZANTINE_RATIOS, AGGREGATORS, SEEDS))
    t0 = time.time()
    for i, (cohort_size, byz_ratio, aggregator, seed) in enumerate(configs):
        result = run_one(depot_partitions, cohort_size, byz_ratio, aggregator, seed, X_test, y_test)
        rows.append(result)
        if (i + 1) % 20 == 0 or (i + 1) == len(configs):
            elapsed = time.time() - t0
            print(f"[{i+1}/{len(configs)}] elapsed={elapsed:.1f}s last={result}")

    results_df = pd.DataFrame(rows)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "robustness_sweep.csv", index=False)

    summary = (results_df.groupby(["cohort_size", "byzantine_ratio", "aggregator"])["f1"]
               .agg(["mean", "std", "count"]).reset_index())
    summary.to_csv(out_dir / "robustness_sweep_summary.csv", index=False)

    raw_log_path = Path("results/raw_logs/robustness_sweep.json")
    raw_log_path.parent.mkdir(parents=True, exist_ok=True)
    raw_log_path.write_text(json.dumps({
        "byzantine_ratios": BYZANTINE_RATIOS, "aggregators": AGGREGATORS, "cohort_sizes": COHORT_SIZES,
        "seeds": SEEDS, "trim_ratio": TRIM_RATIO, "rounds": ROUNDS, "local_epochs": LOCAL_EPOCHS,
        "lr": LR, "batch_size": BATCH_SIZE, "n_configs": len(configs),
    }, indent=2))

    print(f"\nWrote {len(results_df)} rows to {out_dir / 'robustness_sweep.csv'}")
    print(summary.to_string())


if __name__ == "__main__":
    main()

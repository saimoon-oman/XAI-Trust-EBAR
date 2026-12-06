"""Camera revision (R2-2): separate Byzantine attack modes.

Same protocol as run_byzantine_sweep.py (ROUNDS=25, EPOCHS=2, LR=5e-3,
BS=32, MAX_CLIENT_ROWS=1000, TRIM_RATIO=0.25, seeds 0-4) but the Byzantine
clients use ONE attack family per run instead of alternating:
  attack_mode='mixed'      -> alternating label_flip / model_poison (original grid)
  attack_mode='label_flip' -> all Byzantine clients flip labels (1-y)
  attack_mode='model_poison' -> all Byzantine clients scale-poison (scale=-8.0)

Headline subset only: cohort {10,15} x byz {0, 0.3} x aggregator {fedavg,
krum, trimmed_mean} x mode {mixed, label_flip, model_poison} x seeds 0-4
= 90 runs. Malicious subset sampled once per seed, fixed across rounds.
Krum gets true f. Writes robustness_by_attack_mode.csv + summary.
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

BYZANTINE_RATIOS = [0.0, 0.3]
AGGREGATORS = ["fedavg", "krum", "trimmed_mean"]
COHORT_SIZES = [10, 15]
ATTACK_MODES = ["mixed", "label_flip", "model_poison"]
SEEDS = [0, 1, 2, 3, 4]
TRIM_RATIO = 0.25
ROUNDS = 25
LOCAL_EPOCHS = 2
LR = 5e-3
BATCH_SIZE = 32
POISON_SCALE = -8.0
MAX_CLIENT_ROWS = 1000


def build_cohort(depot_partitions: dict, cohort_size: int, byzantine_ratio: float,
                 seed: int, attack_mode: str):
    rng = np.random.default_rng(seed)
    all_depots = sorted(depot_partitions.keys())
    chosen = rng.choice(all_depots, size=cohort_size, replace=False)
    num_byzantine = int(round(byzantine_ratio * cohort_size))
    byzantine_ids = set(rng.choice(chosen, size=num_byzantine, replace=False)) if num_byzantine > 0 else set()

    clients = []
    byz_idx = 0
    for i, depot_id in enumerate(chosen):
        X, y = depot_partitions[depot_id]
        if len(y) > MAX_CLIENT_ROWS:
            idx = rng.choice(len(y), size=MAX_CLIENT_ROWS, replace=False)
            X, y = X[idx], y[idx]
        is_byz = depot_id in byzantine_ids
        if not is_byz:
            attack_type = "none"
        elif attack_mode == "mixed":
            attack_type = ["label_flip", "model_poison"][byz_idx % 2]
            byz_idx += 1
        else:
            attack_type = attack_mode
        clients.append(FLClient(client_id=int(depot_id), X=X, y=y, input_dim=len(FEATURE_COLUMNS),
                                hidden_dims=(64, 32), is_byzantine=is_byz, attack_type=attack_type,
                                poison_scale=POISON_SCALE, seed=seed))
    return clients, num_byzantine


def run_one(depot_partitions, cohort_size, byzantine_ratio, aggregator, attack_mode, seed, X_test, y_test) -> dict:
    clients, num_byzantine = build_cohort(depot_partitions, cohort_size, byzantine_ratio, seed, attack_mode)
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
        final_f1 = float("nan")
        status = f"error: {e}"

    return {
        "cohort_size": cohort_size, "byzantine_ratio": byzantine_ratio, "aggregator": aggregator,
        "attack_mode": attack_mode, "poison_scale": POISON_SCALE, "seed": seed,
        "num_byzantine": num_byzantine, "f1": final_f1, "status": status,
    }


def main():
    df = pd.read_csv("data/synthetic/telemetry.csv")
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)
    depot_partitions = partition_by_depot(train_df, FEATURE_COLUMNS)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=float)

    rows = []
    configs = list(itertools.product(COHORT_SIZES, BYZANTINE_RATIOS, AGGREGATORS, ATTACK_MODES, SEEDS))
    t0 = time.time()
    for i, (cohort_size, byz_ratio, aggregator, attack_mode, seed) in enumerate(configs):
        result = run_one(depot_partitions, cohort_size, byz_ratio, aggregator, attack_mode, seed, X_test, y_test)
        rows.append(result)
        if (i + 1) % 10 == 0 or (i + 1) == len(configs):
            elapsed = time.time() - t0
            print(f"[{i+1}/{len(configs)}] elapsed={elapsed:.1f}s last={result}", flush=True)

    results_df = pd.DataFrame(rows)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "robustness_by_attack_mode.csv", index=False)

    summary = (results_df.groupby(["cohort_size", "byzantine_ratio", "aggregator", "attack_mode"])["f1"]
               .agg(["mean", "std", "count"]).reset_index())
    summary.to_csv(out_dir / "robustness_by_attack_mode_summary.csv", index=False)

    Path("results/raw_logs/robustness_by_attack_mode.json").write_text(json.dumps({
        "byzantine_ratios": BYZANTINE_RATIOS, "aggregators": AGGREGATORS, "cohort_sizes": COHORT_SIZES,
        "attack_modes": ATTACK_MODES, "seeds": SEEDS, "trim_ratio": TRIM_RATIO, "rounds": ROUNDS,
        "local_epochs": LOCAL_EPOCHS, "lr": LR, "batch_size": BATCH_SIZE,
        "poison_scale": POISON_SCALE, "max_client_rows": MAX_CLIENT_ROWS,
        "selection": "random subset per seed, fixed across all 25 rounds, full participation",
        "label_flip": "full 1-y flip before local fit", "n_configs": len(configs),
    }, indent=2))

    print(f"\nWrote {len(results_df)} rows")
    print(summary.to_string())


if __name__ == "__main__":
    main()

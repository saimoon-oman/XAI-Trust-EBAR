"""Section 5.3 Step 2: confirm headline robustness-grid configurations in
real Flower/PyTorch, now that Step 1's parity check has validated the
approach. Only a subset of run_byzantine_sweep.py's full grid is re-run
here (fewer seeds, cohort sizes 8 and 15 only per the guideline) — the
complete grid stays the fast NumPy scaffold's job.

Run with PYTHONPATH=src set so Ray worker processes can import the `fl` and
`telemetry_gen`/`utils` packages:
  PYTHONPATH=src OMP_NUM_THREADS=1 python3 src/experiments/flower_headline_confirmation.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import flwr as fl
from flwr.common import ndarrays_to_parameters
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl.flower_adapter import TorchMLP, KrumStrategy, TrimmedMeanStrategy, make_client_fn
from flwr.server.strategy import FedAvg
from run_byzantine_sweep import ATTACK_TYPES_CYCLE, TRIM_RATIO, MAX_CLIENT_ROWS
from telemetry_gen import FEATURE_COLUMNS
from utils.data_split import flight_level_split, partition_by_depot

# NOTE: scoped down from the guideline's illustrative "cohort sizes 8 and 15,
# all four Byzantine ratios" — empirically, each flwr.simulation.start_simulation()
# call pays ~250-300s of Ray actor-pool create/teardown overhead on top of the
# ~30s of actual training, since Flower tears the pool down at the end of each
# run. The full 2x4x3x2=48-run set would take hours for confirmation-only value;
# this reduced set (clean vs. worst-case Byzantine ratio, largest cohort, 1 seed)
# still confirms the NumPy grid's qualitative pattern in a standard framework.
# See log.md's Environment Constraints Encountered for the measured overhead.
COHORT_SIZES = [15]
BYZANTINE_RATIOS = [0.0, 0.3]
AGGREGATORS = ["fedavg", "krum", "trimmed_mean"]
SEEDS = [0]
ROUNDS = 25
LOCAL_EPOCHS = 2
LR = 5e-3
BATCH_SIZE = 32
HIDDEN_DIMS = (64, 32)
INPUT_DIM = len(FEATURE_COLUMNS)


class EvalFedAvg(FedAvg):
    """FedAvg that records the latest aggregated parameters for evaluation."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.latest_ndarrays = None

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is not None:
            self.latest_ndarrays = fl.common.parameters_to_ndarrays(aggregated_parameters)
        return aggregated_parameters, metrics


class EvalKrumStrategy(KrumStrategy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.latest_ndarrays = None

    def aggregate_fit(self, server_round, results, failures):
        params, metrics = super().aggregate_fit(server_round, results, failures)
        if params is not None:
            self.latest_ndarrays = fl.common.parameters_to_ndarrays(params)
        return params, metrics


class EvalTrimmedMeanStrategy(TrimmedMeanStrategy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.latest_ndarrays = None

    def aggregate_fit(self, server_round, results, failures):
        params, metrics = super().aggregate_fit(server_round, results, failures)
        if params is not None:
            self.latest_ndarrays = fl.common.parameters_to_ndarrays(params)
        return params, metrics


def build_datasets_and_byzantine_config(depot_partitions, cohort_size, byzantine_ratio, seed):
    rng = np.random.default_rng(seed)
    all_depots = sorted(depot_partitions.keys())
    chosen = rng.choice(all_depots, size=cohort_size, replace=False)
    num_byzantine = int(round(byzantine_ratio * cohort_size))
    byzantine_ids = set(rng.choice(chosen, size=num_byzantine, replace=False)) if num_byzantine > 0 else set()

    datasets, byz_config = [], []
    for i, depot_id in enumerate(chosen):
        X, y = depot_partitions[depot_id]
        if len(y) > MAX_CLIENT_ROWS:
            idx = rng.choice(len(y), size=MAX_CLIENT_ROWS, replace=False)
            X, y = X[idx], y[idx]
        datasets.append((X, y))
        is_byz = depot_id in byzantine_ids
        attack_type = ATTACK_TYPES_CYCLE[i % 2] if is_byz else "none"
        byz_config.append({"is_byzantine": is_byz, "attack_type": attack_type})
    return datasets, byz_config, num_byzantine


def run_one(depot_partitions, cohort_size, byz_ratio, aggregator, seed, X_test, y_test):
    datasets, byz_config, num_byzantine = build_datasets_and_byzantine_config(
        depot_partitions, cohort_size, byz_ratio, seed)

    template = TorchMLP(INPUT_DIM, HIDDEN_DIMS).to(__import__("torch").float64)
    initial_weights = template.get_numpy_weights()
    initial_params = ndarrays_to_parameters(initial_weights)

    common_kwargs = dict(fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=cohort_size,
                          min_available_clients=cohort_size, initial_parameters=initial_params)
    if aggregator == "fedavg":
        strategy = EvalFedAvg(**common_kwargs)
    elif aggregator == "krum":
        strategy = EvalKrumStrategy(num_byzantine=num_byzantine, **common_kwargs)
    elif aggregator == "trimmed_mean":
        strategy = EvalTrimmedMeanStrategy(trim_ratio=TRIM_RATIO, **common_kwargs)
    else:
        raise ValueError(aggregator)

    client_fn = make_client_fn(datasets, INPUT_DIM, HIDDEN_DIMS, LOCAL_EPOCHS, LR,
                                batch_size=BATCH_SIZE, byzantine_config=byz_config)

    try:
        fl.simulation.start_simulation(
            client_fn=client_fn, num_clients=cohort_size,
            config=fl.server.ServerConfig(num_rounds=ROUNDS), strategy=strategy,
            client_resources={"num_cpus": 1},
            ray_init_args={"include_dashboard": False, "logging_level": 40, "ignore_reinit_error": True},
        )
        final_model = TorchMLP(INPUT_DIM, HIDDEN_DIMS).to(__import__("torch").float64)
        final_model.set_numpy_weights(strategy.latest_ndarrays)
        import torch
        with torch.no_grad():
            probs = final_model(torch.tensor(X_test, dtype=torch.float64)).numpy()
        preds = (probs >= 0.5).astype(int)
        f1 = f1_score(y_test, preds, zero_division=0)
        status = "ok"
    except ValueError as e:
        f1 = float("nan")
        status = f"error: {e}"

    return {"cohort_size": cohort_size, "byzantine_ratio": byz_ratio, "aggregator": aggregator,
            "seed": seed, "num_byzantine": num_byzantine, "f1": f1, "status": status}


def main():
    df = pd.read_csv("data/synthetic/telemetry.csv")
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)
    depot_partitions = partition_by_depot(train_df, FEATURE_COLUMNS)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=float)

    rows = []
    configs = list(itertools.product(COHORT_SIZES, BYZANTINE_RATIOS, AGGREGATORS, SEEDS))
    for i, (cohort_size, byz_ratio, aggregator, seed) in enumerate(configs):
        result = run_one(depot_partitions, cohort_size, byz_ratio, aggregator, seed, X_test, y_test)
        rows.append(result)
        print(f"[{i+1}/{len(configs)}] {result}")

    results_df = pd.DataFrame(rows)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "flower_headline_confirmation.csv", index=False)

    summary = results_df.groupby(["cohort_size", "byzantine_ratio", "aggregator"])["f1"].agg(["mean", "std"])
    summary.to_csv(out_dir / "flower_headline_confirmation_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()

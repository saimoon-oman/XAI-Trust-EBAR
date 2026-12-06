"""Section 5.3 Step 1: confirm real-Flower FedAvg matches the custom NumPy
orchestrator's FedAvg within numerical tolerance, on a fixed seed and small
cohort, before trusting either for the headline-configuration confirmation
runs. Uses full-batch (no mini-batch shuffling) local training on both sides
specifically so there is no batch-order randomness to reconcile between the
NumPy and PyTorch implementations — isolating the comparison to the
aggregation math and optimizer step itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import flwr as fl
from flwr.common import ndarrays_to_parameters

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl.client import FLClient
from fl.orchestrator import FLOrchestrator
from fl.flower_adapter import TorchMLP, make_client_fn
from flwr.server.strategy import FedAvg

INPUT_DIM = 5
HIDDEN_DIMS = (8, 4)
NUM_CLIENTS = 3
ROUNDS = 5
LOCAL_EPOCHS = 3
LR = 1e-2
SEED = 0


class RecordingFedAvg(FedAvg):
    """Vanilla FedAvg that additionally records the latest aggregated
    parameters, since flwr.simulation.start_simulation doesn't hand the
    final global model back directly."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.latest_ndarrays = None

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is not None:
            self.latest_ndarrays = fl.common.parameters_to_ndarrays(aggregated_parameters)
        return aggregated_parameters, metrics


def make_data(seed=SEED):
    rng = np.random.default_rng(seed)
    datasets = []
    for c in range(NUM_CLIENTS):
        crng = np.random.default_rng(seed * 13 + c)
        X = crng.normal(size=(40, INPUT_DIM))
        y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(float)
        datasets.append((X, y))
    return datasets


def run_numpy_orchestrator(datasets, initial_weights):
    clients = [FLClient(client_id=i, X=X, y=y, input_dim=INPUT_DIM, hidden_dims=HIDDEN_DIMS, seed=SEED)
               for i, (X, y) in enumerate(datasets)]
    for c in clients:
        c.model.l2 = 0.0  # match torch side, which has no weight decay
    orch = FLOrchestrator(clients, input_dim=INPUT_DIM, hidden_dims=HIDDEN_DIMS, aggregator="fedavg", seed=SEED)
    orch.global_model.l2 = 0.0
    orch.global_model.set_weights(initial_weights)
    # No scaler (identity) on both sides, for parity.
    orch.scaler_mean = np.zeros(INPUT_DIM)
    orch.scaler_std = np.ones(INPUT_DIM)
    orch.global_model.set_scaler(orch.scaler_mean, orch.scaler_std)

    global_weights = initial_weights
    huge_batch = 10_000  # forces one full-batch step per local epoch
    for _ in range(ROUNDS):
        client_weights, client_sizes = [], []
        for client in clients:
            w = client.local_train(global_weights, scaler_mean=orch.scaler_mean, scaler_std=orch.scaler_std,
                                    epochs=LOCAL_EPOCHS, lr=LR, batch_size=huge_batch)
            client_weights.append(w)
            client_sizes.append(client.num_samples)
        from fl.aggregators import fedavg
        global_weights = fedavg(client_weights, client_sizes)
    return global_weights


def run_flower_simulation(datasets, initial_weights):
    strategy = RecordingFedAvg(
        fraction_fit=1.0, fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS, min_available_clients=NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(initial_weights),
    )
    # batch_size >= dataset size makes the client's (now mini-batch-capable)
    # trainer behave as full-batch, matching run_numpy_orchestrator above.
    client_fn = make_client_fn(datasets, INPUT_DIM, HIDDEN_DIMS, LOCAL_EPOCHS, LR, batch_size=10_000)
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 1},
        ray_init_args={"include_dashboard": False, "logging_level": 40},
    )
    return strategy.latest_ndarrays


def main():
    torch.manual_seed(SEED)
    datasets = make_data()

    template_model = TorchMLP(INPUT_DIM, HIDDEN_DIMS).to(torch.float64)
    initial_weights = template_model.get_numpy_weights()

    print("Running custom NumPy orchestrator (FedAvg)...")
    numpy_weights = run_numpy_orchestrator(datasets, [w.copy() for w in initial_weights])

    print("Running real Flower simulation (FedAvg)...")
    flower_weights = run_flower_simulation(datasets, [w.copy() for w in initial_weights])

    max_abs_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(numpy_weights, flower_weights)]
    rel_diffs = [float(np.max(np.abs(a - b)) / (np.max(np.abs(a)) + 1e-8))
                 for a, b in zip(numpy_weights, flower_weights)]

    print("\nPer-layer max abs diff:", [f"{d:.2e}" for d in max_abs_diffs])
    print("Per-layer max relative diff:", [f"{d:.2e}" for d in rel_diffs])

    tolerance = 1e-3
    if all(d < tolerance for d in rel_diffs):
        print(f"\nPARITY CONFIRMED: all layers match within relative tolerance {tolerance}.")
    else:
        print(f"\nPARITY CHECK FAILED: some layer exceeds relative tolerance {tolerance} — "
              "investigate before trusting either FedAvg implementation's headline numbers.")


if __name__ == "__main__":
    main()

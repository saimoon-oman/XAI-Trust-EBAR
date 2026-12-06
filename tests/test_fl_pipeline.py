import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fl.client import FLClient
from fl.orchestrator import FLOrchestrator

D = 6


def _make_client_data(client_id, n=120, seed=0):
    rng = np.random.default_rng(seed * 17 + client_id)
    X = rng.normal(size=(n, D))
    y = (X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2] > 0).astype(float)
    return X, y


def _make_cohort(num_clients, byzantine_ids, attack_type, seed=0):
    clients = []
    for cid in range(num_clients):
        X, y = _make_client_data(cid, seed=seed)
        clients.append(FLClient(
            client_id=cid, X=X, y=y, input_dim=D, hidden_dims=(16, 8),
            is_byzantine=cid in byzantine_ids, attack_type=attack_type, seed=seed,
        ))
    return clients


def _accuracy_eval_fn(X_test, y_test):
    def eval_fn(model):
        preds = model.predict(X_test)
        return {"accuracy": float(np.mean(preds == y_test))}
    return eval_fn


def test_fedavg_converges_with_no_byzantine_clients():
    clients = _make_cohort(8, byzantine_ids=set(), attack_type="none", seed=0)
    orch = FLOrchestrator(clients, input_dim=D, hidden_dims=(16, 8), aggregator="fedavg", seed=0)
    X_test, y_test = _make_client_data(999, n=300, seed=0)
    history = orch.run(rounds=15, local_epochs=1, lr=1e-2, eval_fn=_accuracy_eval_fn(X_test, y_test))
    final_acc = history["metrics"][-1]["accuracy"]
    assert final_acc > 0.85


def test_fedavg_degrades_under_model_poisoning():
    honest_clients = _make_cohort(8, byzantine_ids=set(), attack_type="none", seed=1)
    poisoned_clients = _make_cohort(8, byzantine_ids={0, 1, 2}, attack_type="model_poison", seed=1)

    X_test, y_test = _make_client_data(999, n=300, seed=1)
    eval_fn = _accuracy_eval_fn(X_test, y_test)

    acc_honest = FLOrchestrator(honest_clients, input_dim=D, hidden_dims=(16, 8),
                                 aggregator="fedavg", seed=1).run(
        rounds=15, local_epochs=1, lr=1e-2, eval_fn=eval_fn)["metrics"][-1]["accuracy"]
    acc_poisoned = FLOrchestrator(poisoned_clients, input_dim=D, hidden_dims=(16, 8),
                                   aggregator="fedavg", num_byzantine=3, seed=1).run(
        rounds=15, local_epochs=1, lr=1e-2, eval_fn=eval_fn)["metrics"][-1]["accuracy"]

    assert acc_poisoned < acc_honest


def test_krum_more_robust_than_fedavg_under_poisoning():
    poisoned_clients_fedavg = _make_cohort(8, byzantine_ids={0, 1, 2}, attack_type="model_poison", seed=2)
    poisoned_clients_krum = _make_cohort(8, byzantine_ids={0, 1, 2}, attack_type="model_poison", seed=2)

    X_test, y_test = _make_client_data(999, n=300, seed=2)
    eval_fn = _accuracy_eval_fn(X_test, y_test)

    acc_fedavg = FLOrchestrator(poisoned_clients_fedavg, input_dim=D, hidden_dims=(16, 8),
                                 aggregator="fedavg", num_byzantine=3, seed=2).run(
        rounds=15, local_epochs=1, lr=1e-2, eval_fn=eval_fn)["metrics"][-1]["accuracy"]
    acc_krum = FLOrchestrator(poisoned_clients_krum, input_dim=D, hidden_dims=(16, 8),
                               aggregator="krum", num_byzantine=3, seed=2).run(
        rounds=15, local_epochs=1, lr=1e-2, eval_fn=eval_fn)["metrics"][-1]["accuracy"]

    assert acc_krum > acc_fedavg


def test_label_flip_attack_reduces_accuracy_relative_to_clean():
    clean_clients = _make_cohort(6, byzantine_ids=set(), attack_type="none", seed=3)
    flipped_clients = _make_cohort(6, byzantine_ids={0, 1}, attack_type="label_flip", seed=3)

    X_test, y_test = _make_client_data(999, n=300, seed=3)
    eval_fn = _accuracy_eval_fn(X_test, y_test)

    acc_clean = FLOrchestrator(clean_clients, input_dim=D, hidden_dims=(16, 8),
                                aggregator="fedavg", seed=3).run(
        rounds=12, local_epochs=1, lr=1e-2, eval_fn=eval_fn)["metrics"][-1]["accuracy"]
    acc_flipped = FLOrchestrator(flipped_clients, input_dim=D, hidden_dims=(16, 8),
                                  aggregator="fedavg", num_byzantine=2, seed=3).run(
        rounds=12, local_epochs=1, lr=1e-2, eval_fn=eval_fn)["metrics"][-1]["accuracy"]

    assert acc_flipped <= acc_clean

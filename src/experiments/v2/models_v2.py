"""Datasets and federated models shared by v2 experiments (E1, E2, fidelity).

load_dataset(name) -> dict(X_train, y_train, clients, X_test, test_meta, features, pool)
  px4sih (D2): windows; train/test by flight within depot (data-freeze-v1 splits); clients = depot x 3 groups.
  uav_attack (D1): test-only; the model is trained on D2 restricted to the 26 schema channels (182 features).
  synthetic (D5): CSDE v1 generator output; rows; split by flight 70/10/20 (seed 0); clients = 15 depots.
fedavg_models(name, seed, rounds=20, snapshots=(5, 10, 15, 20), aggregator) -> {round: ScoringModel}
  Deterministic (seeded clients, PCG64 client grouping); cached as canonical θ JSON in results/v2/raw/models/.
Input handling (standardise with train mean/std, NaN -> 0) is folded into θ exactly (audit.model_io).
"""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from audit.canon import canon_json
from audit.model_io import ScoringModel
from data.common import windows_path
from data.schema import CHANNEL_NAMES
from data.windowing import feature_names
from fl.client import FLClient
from fl.orchestrator import FLOrchestrator

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
CACHE = ROOT / "results" / "v2" / "raw" / "models"
META = ("flight_id", "t_start", "t_end", "label", "onset", "attack_type")
K = 15


def standardiser(X: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m, s = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    return np.where(np.isfinite(m), m, 0.0), np.where(np.isfinite(s) & (s >= 1e-8), s, 1.0)


def _d2(features=None):
    w = pd.read_csv(windows_path("px4sih"))
    splits = json.loads((PROC / "px4sih" / "splits.json").read_text())
    flights = pd.read_csv(PROC / "px4sih" / "flights.csv")
    feats = features or [c for c in w.columns if c not in META]
    return w, splits, flights.set_index("flight_id")["depot"], feats


@lru_cache(maxsize=4)
def load_dataset(name: str) -> dict:
    rng = np.random.Generator(np.random.PCG64(0))
    if name in ("px4sih", "uav_attack"):
        feats = None if name == "px4sih" else feature_names(CHANNEL_NAMES)
        w, splits, depot, feats = _d2(feats)
        tr = w[w.flight_id.isin(splits["train"])]
        clients = np.full(len(tr), -1)
        for d in sorted(depot.unique()):
            ids = np.array(sorted(f for f in splits["train"] if depot[f] == d))
            rng.shuffle(ids)
            for g, grp in enumerate(np.array_split(ids, 3)):
                clients[tr.flight_id.isin(grp).to_numpy()] = (d - 1) * 3 + g
        if name == "px4sih":
            te = w[w.flight_id.isin(splits["test"])]
        else:
            te = pd.read_csv(windows_path("uav_attack"))
        return dict(X_train=tr[feats].to_numpy(np.float64), y_train=tr["label"].to_numpy(), clients=clients,
                    X_test=te[feats].to_numpy(np.float64), test_meta=te[["flight_id", "t_start", "label"]].reset_index(drop=True),
                    features=list(feats))
    if name == "synthetic":
        d = pd.read_csv(ROOT / "data" / "synthetic" / "telemetry.csv")
        feats = [c for c in d.columns if c not in ("depot_id", "flight_id", "timestep", "label", "attack_type")]
        fl = np.array(sorted(d.flight_id.unique()))
        rng.shuffle(fl)
        n = len(fl)
        train_f, test_f = set(fl[: int(0.7 * n)]), set(fl[int(0.8 * n):])
        tr, te = d[d.flight_id.isin(train_f)], d[d.flight_id.isin(test_f)]
        meta = te[["flight_id", "timestep", "label"]].rename(columns={"timestep": "t_start"}).reset_index(drop=True)
        return dict(X_train=tr[feats].to_numpy(np.float64), y_train=tr["label"].to_numpy(), clients=tr["depot_id"].to_numpy(),
                    X_test=te[feats].to_numpy(np.float64), test_meta=meta, features=feats)
    if name in ("uav_nidd", "rflymad"):   # X15: frozen splits and the 15 clients of fl_data; raw features as above
        from experiments.v2 import fl_data
        f = fl_data._load_frames(name)
        tr, te = f["tr"], f["te"]
        meta = te[["flight_id", "t_start", "label"]].reset_index(drop=True)
        return dict(X_train=tr[f["feats"]].to_numpy(np.float64), y_train=tr["label"].to_numpy().astype(int),
                    clients=np.asarray(f["cid"]), X_test=te[f["feats"]].to_numpy(np.float64), test_meta=meta,
                    features=list(f["feats"]))
    raise ValueError(name)


def _cache_path(name, agg, seed, rnd):
    return CACHE / f"{name}_{agg}_s{seed}_r{rnd}.theta.json"


def fedavg_models(name: str, seed: int, rounds: int = 20, snapshots=(5, 10, 15, 20), aggregator: str = "fedavg") -> dict:
    paths = {r: _cache_path(name, aggregator, seed, r) for r in snapshots}
    if all(p.exists() for p in paths.values()):
        return {r: ScoringModel.from_theta(json.loads(p.read_text())) for r, p in paths.items()}
    ds = load_dataset(name)
    m, s = standardiser(ds["X_train"])
    Z = np.where(np.isnan((ds["X_train"] - m) / s), 0.0, (ds["X_train"] - m) / s)
    clients = [FLClient(i, Z[ds["clients"] == c], ds["y_train"][ds["clients"] == c], input_dim=Z.shape[1], seed=seed)
               for i, c in enumerate(sorted(set(ds["clients"].tolist()) - {-1}))]
    orch = FLOrchestrator(clients, input_dim=Z.shape[1], aggregator=aggregator, num_byzantine=0, seed=seed)
    orch.scaler_mean, orch.scaler_std = np.zeros(Z.shape[1]), np.ones(Z.shape[1])
    orch.global_model.set_scaler(orch.scaler_mean, orch.scaler_std)
    CACHE.mkdir(parents=True, exist_ok=True)
    done = {"round": 0}

    def snapshot(model):  # called by the orchestrator after every round
        done["round"] += 1
        if done["round"] in snapshots:
            sm = ScoringModel.from_mlp(model, mean=m, std=s)
            paths[done["round"]].write_bytes(canon_json(sm.theta_obj()))
        return {}
    orch.run(rounds=rounds, local_epochs=1, lr=1e-3, batch_size=64, eval_fn=snapshot)
    return {r: ScoringModel.from_theta(json.loads(paths[r].read_text())) for r in snapshots}

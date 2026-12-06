"""Federated datasets for the v2 grids (P07.3): K = 15 clients per dataset, standardised features.

load(name) -> FLData. ``name`` is a dataset id, or "<train>><test>" for cross-dataset transfer
("px4sih>uav_attack", "uav_sead>uav_attack"), which trains on <train> restricted to the 26 schema
channels (182 features) and tests on all of <test>.

Splits are the frozen ones (data-freeze-v1, splits.json): train = splits["train"], test = splits["test"];
the validation split is unused (fixed threshold 0.5). Windows with label -1 (onset unknown) are dropped.
Standardisation: mean/std of the pooled training windows (NaN-aware); NaN -> 0 after standardising.
(Pooled statistics are what a secure sum of per-client sums would give; stated as a limitation.)

Client construction (K = 15; documented in docs/preregistration.md):
  px4sih    depot x 3 flight groups (5 depots; as in models_v2, PCG64(0))
  synthetic the 15 depots of the v1 generator (train flights only)
  uav_sead  platform-level: the training sessions of each hardware signature (``hw_sig``) form one
            platform; the 15 clients are allotted to platforms by largest remainder on window count
            (>= 1 each) and each platform's sessions are dealt round-robin (shuffled, PCG64(0))
  rflymad, alfa, mendeley, uav_nidd
            no natural client: training flights/blocks sorted by class, shuffled within class (PCG64(0))
            and dealt round-robin to 15 clients
uav_nidd is subsampled 1-in-10 within each 1,000-row block (memory); every other dataset is used whole.
Per-client row cap (1,000, as CSDE) and the per-seed row sample happen in the FL engine.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from data.common import windows_path
from data.schema import CHANNEL_NAMES
from data.windowing import feature_names

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
K = 15
META = ("flight_id", "t_start", "t_end", "label", "onset", "attack_type")
TTD_DATASETS = {"px4sih", "synthetic", "uav_sead", "rflymad", "alfa", "uav_attack"}
NIDD_STRIDE = 10


@dataclass
class FLData:
    name: str
    clients: list            # [(X, y)] standardised, one per client
    X_test: np.ndarray
    y_test: np.ndarray
    meta: pd.DataFrame       # flight_id, t_start, label, cls, onset (per test window)
    features: list
    ttd: bool

    @property
    def X_train(self):
        return np.vstack([c[0] for c in self.clients])

    @property
    def y_train(self):
        return np.concatenate([c[1] for c in self.clients])


def _standardise(Xtr, Xte):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m, s = np.nanmean(Xtr, axis=0), np.nanstd(Xtr, axis=0)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.where(np.isfinite(s) & (s >= 1e-8), s, 1.0)

    def z(X):
        Z = (X - m) / s
        return np.where(np.isfinite(Z), Z, 0.0)
    return z(Xtr), z(Xte)


def _round_robin(units: pd.DataFrame, unit_col: str, k: int = K) -> dict:
    """units: one row per unit with columns [unit_col, 'class']. Returns unit -> client."""
    rng = np.random.Generator(np.random.PCG64(0))
    order = []
    for _, g in units.sort_values(unit_col).groupby("class", sort=True):
        ids = g[unit_col].to_numpy().copy()
        rng.shuffle(ids)
        order += ids.tolist()
    return {u: i % k for i, u in enumerate(order)}


def _largest_remainder(weights: pd.Series, k: int) -> dict:
    w = weights / weights.sum() * k
    alloc = np.maximum(np.floor(w).astype(int), 1)
    while alloc.sum() > k:
        alloc[alloc.idxmax()] -= 1
    rem = (w - np.floor(w)).sort_values(ascending=False)
    for key in rem.index:
        if alloc.sum() >= k:
            break
        alloc[key] += 1
    return alloc.to_dict()


def _read(ds: str, stride: int = 1) -> pd.DataFrame:
    if stride == 1:
        return pd.read_csv(windows_path(ds))
    parts = []
    for ch in pd.read_csv(windows_path(ds), chunksize=200_000):
        parts.append(ch[(ch.index.to_numpy() % stride) == 0])
    return pd.concat(parts)


def _client_ids(name: str, tr: pd.DataFrame, flights: pd.DataFrame | None) -> np.ndarray:
    if name == "synthetic":
        return tr["depot_id"].to_numpy() - tr["depot_id"].min()
    if name == "px4sih":
        rng = np.random.Generator(np.random.PCG64(0))
        depot = flights.set_index("flight_id")["depot"]
        cid = np.full(len(tr), -1)
        train_f = sorted(tr.flight_id.unique())
        for d in sorted(depot.unique()):
            ids = np.array(sorted(f for f in train_f if depot[f] == d))
            rng.shuffle(ids)
            for g, grp in enumerate(np.array_split(ids, 3)):
                cid[tr.flight_id.isin(grp).to_numpy()] = (d - 1) * 3 + g
        return cid
    fl = flights[flights.flight_id.isin(tr.flight_id.unique())].copy()
    if name == "uav_sead":
        win = tr.groupby("flight_id").size()
        fl["w"] = fl.flight_id.map(win).fillna(0)
        alloc = _largest_remainder(fl.groupby("hw_sig")["w"].sum(), K)
        mapping, base = {}, 0
        for sig in sorted(alloc):
            sess = fl[fl.hw_sig == sig].groupby("session")["class"].agg(lambda s: s.mode().iloc[0]).reset_index()
            rr = _round_robin(sess, "session", alloc[sig])
            for f, s in fl[fl.hw_sig == sig][["flight_id", "session"]].itertuples(index=False):
                mapping[f] = base + rr[s]
            base += alloc[sig]
        return tr.flight_id.map(mapping).to_numpy()
    rr = _round_robin(fl[["flight_id", "class"]], "flight_id")
    return tr.flight_id.map(rr).to_numpy()


def _class_of(name: str, df: pd.DataFrame, flights: pd.DataFrame | None) -> np.ndarray:
    if "attack_type" in df.columns:
        return df["attack_type"].astype(str).to_numpy()
    if flights is not None and "class" in flights.columns:
        return df.flight_id.map(flights.set_index("flight_id")["class"]).astype(str).to_numpy()
    return np.where(df.label.to_numpy() == 1, "attack", "normal")


def _onset(df: pd.DataFrame) -> np.ndarray:
    if "onset" in df.columns and df["onset"].notna().any():
        return df["onset"].to_numpy(dtype=float)
    # derive: first labelled time per flight, only if the flight starts normal
    first = df[df.label == 1].groupby("flight_id")["t_start"].min()
    start = df.groupby("flight_id")["t_start"].min()
    ok = first[first > start.reindex(first.index)]
    return df.flight_id.map(ok).to_numpy(dtype=float)


@lru_cache(maxsize=3)
def load(name: str) -> FLData:
    if ">" in name:
        src, dst = name.split(">")
        feats = feature_names(CHANNEL_NAMES)
        a, b = _load_frames(src), _load_frames(dst)
        tr = a["tr"]
        te = b["all"] if dst == "uav_attack" else b["te"]
        return _assemble(name, tr, te, feats, a["cid"], b["flights"], dst in TTD_DATASETS)
    f = _load_frames(name)
    return _assemble(name, f["tr"], f["te"], f["feats"], f["cid"], f["flights"], name in TTD_DATASETS)


def _load_frames(name: str) -> dict:
    if name == "synthetic":
        d = pd.read_csv(ROOT / "data" / "synthetic" / "telemetry.csv")
        d = d.rename(columns={"timestep": "t_start"})
        feats = [c for c in d.columns if c not in ("depot_id", "flight_id", "t_start", "label", "attack_type")]
        fl = np.array(sorted(d.flight_id.unique()))
        np.random.Generator(np.random.PCG64(0)).shuffle(fl)
        n = len(fl)
        tr, te = d[d.flight_id.isin(set(fl[: int(0.7 * n)]))], d[d.flight_id.isin(set(fl[int(0.8 * n):]))]
        return dict(tr=tr, te=te, all=d, feats=feats, cid=_client_ids(name, tr, None), flights=None)
    w = _read(name, NIDD_STRIDE if name == "uav_nidd" else 1)
    w = w[w.label != -1]
    flights = pd.read_csv(PROC / name / "flights.csv")
    feats = [c for c in w.columns if c not in META]
    if name == "uav_attack":
        return dict(tr=None, te=w, all=w, feats=feats, cid=None, flights=flights)
    splits = json.loads((PROC / name / "splits.json").read_text())
    tr = w[w.flight_id.isin(set(splits["train"]))]
    te = w[w.flight_id.isin(set(splits["test"]))]
    return dict(tr=tr, te=te, all=w, feats=feats, cid=_client_ids(name, tr, flights), flights=flights)


def _assemble(name, tr, te, feats, cid, flights_te, ttd) -> FLData:
    Xtr, Xte = _standardise(tr[feats].to_numpy(np.float64), te[feats].to_numpy(np.float64))
    ytr = tr["label"].to_numpy().astype(int)
    clients = [(Xtr[cid == k], ytr[cid == k]) for k in range(K)]
    if any(len(c[1]) == 0 for c in clients):
        raise RuntimeError(f"{name}: empty client")
    meta = pd.DataFrame({"flight_id": te.flight_id.to_numpy(), "t_start": te.t_start.to_numpy(dtype=float),
                         "label": te.label.to_numpy().astype(int), "cls": _class_of(name, te, flights_te),
                         "onset": _onset(te)})
    return FLData(name, clients, Xte, meta["label"].to_numpy(), meta, list(feats), ttd)

"""X11 (exploratory, docs/preregistration.md "X9-X12"): is weak detection a property of the data or of our model?

    python -m experiments.v2.x11_detector --dataset px4sih --out DIR [--device cuda] [--search 20/30] [--seeds 0-9]

Centralised only, the E3 train/test flight split and standardisation (experiments.v2.fl_data). Per seed, 20 % of the
training flights (grouped by flight, Generator PCG64([seed, 11])) form a validation split; the test set is used once
per seed. Hyperparameters: random search on seed 0's validation split, selected by validation average precision
(threshold-free); the chosen configuration is then trained for seeds 0-9. Threshold: 0.5 and the validation-F1-optimal
threshold.
  hgb  sklearn HistGradientBoostingClassifier, 30 configurations (early stopping on the validation split)
  cnn  temporal 1-D CNN over the last L = 8 windows of the same flight (left-padded with the flight's first window),
       PyTorch, 20 configurations, Adam, early stopping on validation loss (patience 5, max 40 epochs)
Writes <out>/x11_<dataset>.jsonl (one line per model x seed) and x11_<dataset>_search.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

L_SEQ = 8


def load(name: str):
    from experiments.v2.fl_data import _load_frames, _standardise
    f = _load_frames(name)
    tr, te, feats = f["tr"], f["te"], f["feats"]
    Xtr, Xte = _standardise(tr[feats].to_numpy(np.float64), te[feats].to_numpy(np.float64))
    return (Xtr.astype(np.float32), tr.label.to_numpy().astype(int), tr.flight_id.to_numpy(), tr.t_start.to_numpy(float),
            Xte.astype(np.float32), te.label.to_numpy().astype(int), te.flight_id.to_numpy(), te.t_start.to_numpy(float))


def seq_index(flight, t, L: int = L_SEQ) -> np.ndarray:
    """Row indices (n, L) of the last L windows of the same flight ending at each row, in time order; positions before
    the flight's first window repeat the first window."""
    order = np.lexsort((t, flight))
    idx = np.empty((len(flight), L), dtype=np.int64)
    fo = flight[order]
    start = np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(fo)]))           # position of the flight's first row (sorted)
    pos = np.arange(len(fo))
    for k in range(L):
        p = np.maximum(pos - (L - 1 - k), first)
        idx[order, k] = order[p]
    return idx


def best_threshold(y, p) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 201)))
    f = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f))])


def metrics(y, p, thr) -> dict:
    return {"f1_05": float(f1_score(y, p >= 0.5, zero_division=0)), "f1_thr": float(f1_score(y, p >= thr, zero_division=0)),
            "thr": thr, "auroc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
            "auprc": float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan")}


def split(flights, seed: int):
    u = np.array(sorted(set(flights)))
    np.random.Generator(np.random.PCG64([seed, 11])).shuffle(u)
    val = set(u[: max(1, int(round(0.2 * len(u))))])
    m = np.array([f in val for f in flights])
    return ~m, m


# ---------------------------------------------------------------- gradient-boosted trees
def hgb_space(rng):
    return {"learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
            "max_leaf_nodes": int(rng.choice([15, 31, 63, 127])), "min_samples_leaf": int(rng.choice([10, 20, 50, 100])),
            "l2_regularization": float(rng.choice([0.0, 0.1, 1.0])), "class_weight": rng.choice([None, "balanced"])}


def hgb_fit(hp, X, y, Xv, yv, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    # sklearn's own early stopping draws a random row split; we choose the iteration count on the grouped
    # validation flights instead (every 25 iterations, by validation average precision)
    best, best_it = -1.0, 50
    m = HistGradientBoostingClassifier(max_iter=500, early_stopping=False, random_state=seed, **hp).fit(X, y)
    for it, pv in enumerate(m.staged_predict_proba(Xv), start=1):
        if it % 25 == 0:
            ap = average_precision_score(yv, pv[:, 1])
            if ap > best:
                best, best_it = ap, it
    m = HistGradientBoostingClassifier(max_iter=best_it, early_stopping=False, random_state=seed, **hp).fit(X, y)
    return m, best


# ---------------------------------------------------------------- temporal CNN
def cnn_space(rng):
    return {"hidden": int(rng.choice([32, 64, 128])), "dropout": float(rng.choice([0.0, 0.2, 0.4])),
            "lr": float(np.exp(rng.uniform(np.log(1e-4), np.log(3e-3)))), "weight_decay": float(rng.choice([0.0, 1e-4, 1e-3])),
            "pos_weight": str(rng.choice(["1", "balanced"]))}


def cnn_fit(hp, X, idx_tr, y_tr, idx_v, y_v, seed, device):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    d = X.shape[1]
    net = nn.Sequential(nn.Conv1d(d, hp["hidden"], 3, padding=1), nn.ReLU(), nn.Dropout(hp["dropout"]),
                        nn.Conv1d(hp["hidden"], hp["hidden"], 3, padding=1), nn.ReLU(),
                        nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Dropout(hp["dropout"]), nn.Linear(hp["hidden"], 1)).to(device)
    Xt = torch.as_tensor(X, device=device)
    pw = 1.0 if hp["pos_weight"] == "1" else float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    g = np.random.Generator(np.random.PCG64([seed, 12]))
    yt = torch.as_tensor(y_tr, dtype=torch.float32, device=device)

    def logits(idx):
        out = []
        net.eval()
        with torch.no_grad():
            for b in range(0, len(idx), 4096):
                ib = torch.as_tensor(idx[b:b + 4096], device=device)
                out.append(net(Xt[ib].transpose(1, 2)).reshape(-1))
        return torch.cat(out)

    best, best_state, bad = np.inf, None, 0
    yv = torch.as_tensor(y_v, dtype=torch.float32, device=device)
    for _ in range(40):
        net.train()
        perm = g.permutation(len(idx_tr))
        for b in range(0, len(perm), 256):
            sel = perm[b:b + 256]
            ib = torch.as_tensor(idx_tr[sel], device=device)
            opt.zero_grad()
            loss = lossf(net(Xt[ib].transpose(1, 2)).reshape(-1), yt[torch.as_tensor(sel, device=device)])
            loss.backward()
            opt.step()
        vl = float(lossf(logits(idx_v), yv))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(best_state)
    predict = lambda idx: torch.sigmoid(logits(idx)).cpu().numpy().astype(np.float64)  # noqa: E731
    return predict, average_precision_score(y_v, predict(idx_v))


def run(name: str, out: Path, device: str, n_hgb: int, n_cnn: int, seeds) -> None:
    Xtr, ytr, ftr, ttr, Xte, yte, fte, tte = load(name)
    out.mkdir(parents=True, exist_ok=True)
    rows, search = [], {}
    tr0, va0 = split(ftr, 0)
    # --- search on seed 0's validation split
    rng = np.random.Generator(np.random.PCG64([0, 13]))
    res = []
    for k in range(n_hgb):
        hp = hgb_space(rng)
        _, ap = hgb_fit(hp, Xtr[tr0], ytr[tr0], Xtr[va0], ytr[va0], 0)
        res.append((ap, hp))
    search["hgb"] = [{"val_ap": a, **h} for a, h in res]
    hgb_hp = max(res, key=lambda r: r[0])[1]
    X_all = np.vstack([Xtr, Xte])
    off = len(Xtr)
    idx_tr_all, idx_te = seq_index(ftr, ttr), seq_index(fte, tte) + off
    res = []
    if n_cnn:
        for k in range(n_cnn):
            hp = cnn_space(rng)
            _, ap = cnn_fit(hp, X_all, idx_tr_all[tr0], ytr[tr0], idx_tr_all[va0], ytr[va0], 0, device)
            res.append((ap, hp))
        search["cnn"] = [{"val_ap": a, **h} for a, h in res]
        cnn_hp = max(res, key=lambda r: r[0])[1]
    (out / f"x11_{name}_search.json").write_text(json.dumps(search, indent=1, default=str) + "\n")
    for s in seeds:
        tr, va = split(ftr, s)
        t0 = time.perf_counter()
        m, _ = hgb_fit(hgb_hp, Xtr[tr], ytr[tr], Xtr[va], ytr[va], s)
        thr = best_threshold(ytr[va], m.predict_proba(Xtr[va])[:, 1])
        rows.append({"dataset": name, "model": "hgb", "seed": s, **metrics(yte, m.predict_proba(Xte)[:, 1], thr),
                     "seconds": round(time.perf_counter() - t0, 1), "hp": hgb_hp})
        if n_cnn:
            t0 = time.perf_counter()
            pred, _ = cnn_fit(cnn_hp, X_all, idx_tr_all[tr], ytr[tr], idx_tr_all[va], ytr[va], s, device)
            thr = best_threshold(ytr[va], pred(idx_tr_all[va]))
            rows.append({"dataset": name, "model": "cnn", "seed": s, **metrics(yte, pred(idx_te), thr),
                         "seconds": round(time.perf_counter() - t0, 1), "hp": cnn_hp})
        (out / f"x11_{name}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
        print(json.dumps(rows[-1], default=str), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--search", default="30/20", help="hgb/cnn configurations")
    ap.add_argument("--seeds", default="0-9")
    a = ap.parse_args(argv)
    n_hgb, n_cnn = (int(v) for v in a.search.split("/"))
    lo, hi = (int(v) for v in a.seeds.split("-"))
    run(a.dataset, a.out, a.device, n_hgb, n_cnn, range(lo, hi + 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

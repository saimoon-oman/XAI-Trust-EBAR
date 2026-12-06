"""FL engine v2 (P07.3): one federated (or centralised) run -> metrics + traces.

Settings as CSDE unless the run config overrides them: 25 rounds, 2 local epochs, Adam lr 5e-3, batch 32,
max 1,000 rows per client (sampled once per seed), full participation, stateless clients (Adam state reset
each round). Models: "mlp" (64-32, primary), "tabtransformer" (E3 only), "gbt" (centralised reference:
sklearn HistGradientBoostingClassifier). Determinism: every random choice uses np.random.Generator(PCG64)
seeded from (seed, purpose[, client]); no global seeding.

Byzantine clients (f of K): sampled once per seed ("static") or every round ("rotating").
  label_flip  trains on 1 - y;   scale  sends lambda * (honest update), lambda = -8
  alie / ipm_<eps> / minmax / minsum  omniscient: computed from the round's benign updates (no training)
The server aggregates updates u_i = w_i - w with tolerance f_hat (= true f, or cfg["f_hat"]).
Optional privacy (P10): cfg["dp_sigma"] adds Gaussian noise sigma * sensitivity to the aggregate of
updates clipped to cfg["dp_clip"]; cfg["rkrum_m"] = randomized top-m Krum.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from fl import aggregators_v2 as AG
from fl import attacks_adaptive as AT

DEFAULTS = dict(K=15, rounds=25, local_epochs=2, lr=5e-3, batch=32, max_rows=1000, poison_scale=-8.0,
                set="static", f=0, f_hat=None, attack="none", aggregator="fedavg", model="mlp", mode="fl",
                threshold=0.5, dp_eps=None, dp_delta=None, dp_sigma=None, dp_clip=None, rkrum_m=None,
                allow_invalid=False, record_norms=False,
                partition=None, rg_rho=None, rg_k_mad=None, rg_patience=None)  # exploratory X1/X3 (post-CP5)
PURPOSE = {"rows": 1, "byz": 2, "init": 3, "client": 4, "dp": 5, "rkrum": 6, "gbt": 7, "cohort": 8, "iid": 9}


def gen(seed: int, purpose: str, *extra: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64([int(seed), PURPOSE[purpose], *map(int, extra)]))


def flat(ws) -> np.ndarray:
    return np.concatenate([w.ravel() for w in ws])


def unflat(v: np.ndarray, template) -> list:
    out, i = [], 0
    for w in template:
        out.append(v[i:i + w.size].reshape(w.shape).copy())
        i += w.size
    return out


def make_model(kind: str, d: int, seed: int):
    init_seed = int(gen(seed, "init").integers(2**31))
    if kind == "mlp":
        from models.mlp_trust import MLPTrust
        return MLPTrust(input_dim=d, hidden_dims=(64, 32), seed=init_seed)
    if kind == "tabtransformer":
        from models.tabtransformer import TabTransformer
        return TabTransformer(input_dim=d, seed=init_seed)
    raise ValueError(kind)


# ---------------- metrics ----------------
def metrics(p: np.ndarray, meta, threshold: float = 0.5, ttd: bool = True) -> dict:
    y = meta["label"].to_numpy()
    yhat = (p >= threshold).astype(int)
    out = {"f1": float(f1_score(y, yhat, zero_division=0)),
           "auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
           "accuracy": float((y == yhat).mean()), "n_test": int(len(y)), "pos_rate_test": float(y.mean())}
    cls = meta["cls"].to_numpy()
    normal = meta.loc[meta.label == 0, "cls"].mode().iloc[0] if (meta.label == 0).any() else None
    per = {}
    for c in sorted(set(cls) - {normal}):
        m = (cls == c) | (cls == normal)
        if y[m].sum() > 0:
            per[c] = float(f1_score(y[m], yhat[m], zero_division=0))
    out["per_class_f1"] = per
    if ttd:
        df = meta.assign(alarm=yhat)
        att = df[df.onset.notna()]
        delays = []
        for _, g in att.groupby("flight_id"):
            on = g.onset.iloc[0]
            hit = g[(g.alarm == 1) & (g.t_start + 1.0 > on)]
            delays.append(float(max(hit.t_start.min() - on, 0.0)) if len(hit) else np.nan)
        d = np.array(delays)
        ok = d[np.isfinite(d)]
        out["ttd"] = {"n_attacked_flights": int(len(d)), "detected": int(len(ok)),
                      "median_s": float(np.median(ok)) if len(ok) else None,
                      "p90_s": float(np.percentile(ok, 90)) if len(ok) else None}
        ben = df.groupby("flight_id").filter(lambda g: (g.label == 0).all() and g.onset.isna().all())
        hours = len(ben) / 3600.0  # 1 s windows
        out["false_alarms_per_flight_hour"] = float(ben.alarm.sum() / hours) if hours > 0 else None
    return out


# ---------------- runs ----------------
def _rows(data, seed, max_rows):
    out = []
    for k, (X, y) in enumerate(data.clients):
        if len(y) > max_rows:
            idx = np.sort(gen(seed, "rows", k).choice(len(y), size=max_rows, replace=False))
            X, y = X[idx], y[idx]
        out.append((X, y))
    return out


def run(data, cfg: dict, seed: int) -> dict:
    c = dict(DEFAULTS, **cfg)
    t0 = time.perf_counter()
    clients = _rows(data, seed, c["max_rows"])
    if c["K"] < len(clients):   # E6: a seeded cohort of K of the dataset's clients
        pick = sorted(int(i) for i in gen(seed, "cohort").choice(len(clients), size=c["K"], replace=False))
        clients = [clients[i] for i in pick]
    if c["partition"] == "iid":   # X1 control: same pooled rows, dealt uniformly at random to the same number of clients
        X = np.concatenate([a for a, _ in clients]); y = np.concatenate([b for _, b in clients])
        perm = gen(seed, "iid").permutation(len(y))
        clients = [(X[i], y[i]) for i in np.array_split(perm, len(clients))]
    elif c["partition"] is not None:
        raise ValueError(f"unknown partition {c['partition']!r}")
    if c["dp_eps"] is not None and np.isfinite(float(c["dp_eps"])):
        from privacy.dpfedavg import sigma_for
        c["dp_sigma"] = sigma_for(float(c["dp_eps"]), c["rounds"], float(c["dp_delta"]))
    if c["mode"] == "central":
        res = _central(data, clients, c, seed)
    else:
        res = _federated(data, clients, c, seed)
    res["seconds"] = time.perf_counter() - t0
    return res


def _central(data, clients, c, seed):
    X = np.vstack([x for x, _ in clients])
    y = np.concatenate([t for _, t in clients])
    if c["model"] == "gbt":
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(random_state=int(gen(seed, "gbt").integers(2**31)))
        m.fit(X, y)
        p = m.predict_proba(data.X_test)[:, 1]
    else:
        m = make_model(c["model"], X.shape[1], seed)
        rng = gen(seed, "client", 0)
        m.fit(X, y, epochs=c["rounds"] * c["local_epochs"], lr=c["lr"], batch_size=c["batch"], rng=rng)
        p = m.predict_proba(data.X_test)
        p = p[:, 1] if p.ndim == 2 else p
    return {"status": "ok", "metrics": metrics(p, data.meta, c["threshold"], data.ttd)}


def _byz_set(rng, K, f):
    return sorted(int(i) for i in rng.choice(K, size=f, replace=False)) if f > 0 else []


def _federated(data, clients, c, seed):
    K, f = len(clients), int(c["f"])
    f_hat = int(c["f_hat"] if c["f_hat"] is not None else f)
    name = c["aggregator"]
    valid = AG.is_valid(name, K, f_hat)
    if not (valid or (c["allow_invalid"] and AG.is_executable(name, K, f_hat))):
        return {"status": "invalid", "reason": f"{name} not executable at K={K}, f_hat={f_hat}"}
    rg_kw = {k: c["rg_" + k] for k in ("rho", "k_mad", "patience") if c["rg_" + k] is not None}
    if rg_kw and name != "repgate":
        raise ValueError("rg_* parameters apply to repgate only")
    agg = AG.make(name, **rg_kw)
    if not valid:
        from functools import partial
        agg = partial(agg, force=True)
    model = make_model(c["model"], clients[0][0].shape[1], seed)
    template = model.get_weights()
    w = flat(template)
    crng = [gen(seed, "client", k) for k in range(K)]
    brng = gen(seed, "byz")
    byz = _byz_set(brng, K, f)
    trace = {"byz": [], "selected": [], "excluded": [], "update_norms": []}
    dp_rng = gen(seed, "dp")
    rk_rng = gen(seed, "rkrum")
    attack = c["attack"] if f > 0 else "none"
    for rnd in range(c["rounds"]):
        if c["set"] == "rotating" and rnd > 0:
            byz = _byz_set(brng, K, f)
        trace["byz"].append(byz)
        U = np.zeros((K, w.size))
        need_train = [k for k in range(K) if k not in byz or attack in AT.TRAINING]
        for k in need_train:
            X, y = clients[k]
            if k in byz and attack == "label_flip":
                y = 1 - y
            model.set_weights(unflat(w, template))
            model._adam_state = None
            model.fit(X, y, epochs=c["local_epochs"], lr=c["lr"], batch_size=c["batch"], rng=crng[k])
            U[k] = flat(model.get_weights()) - w
            if k in byz and attack == "scale":
                U[k] *= c["poison_scale"]
        if byz and attack in AT.OMNISCIENT:
            benign = U[[k for k in range(K) if k not in byz]]
            mal = AT.malicious(attack, benign, K, f)
            U[byz] = mal
        if c["record_norms"]:
            trace["update_norms"].append([float(x) for x in np.linalg.norm(U, axis=1)])
        if c["dp_clip"] is not None:
            U = AG.clip(U, float(c["dp_clip"]))
        if c["rkrum_m"]:
            from privacy.krum_identity import randomized_krum
            r = randomized_krum(U, f_hat, int(c["rkrum_m"]), rk_rng)
        else:
            if hasattr(agg, "set_context"):
                agg.set_context(w, rnd)
            r = agg(U, f_hat)
        vec = r.vector
        if c["dp_sigma"]:
            from privacy.dpfedavg import sensitivity
            sens = sensitivity(name if not c["rkrum_m"] else "krum", K, f_hat, float(c["dp_clip"]))
            vec = vec + dp_rng.normal(0.0, float(c["dp_sigma"]) * sens, size=vec.shape)
        if c["rkrum_m"]:
            # P10.2 identity leak: candidates (posterior 1/m before seeing the model) and whether a curious reader
            # holding every update identifies the selected client as argmax cosine with the released update
            cos = (U @ vec) / (np.linalg.norm(U, axis=1) * np.linalg.norm(vec) + 1e-300)
            trace.setdefault("rk_candidates", []).append(r.info.get("candidates"))
            trace.setdefault("rk_cos_match", []).append(bool(int(np.argmax(cos)) == r.selected[0]))
        w = w + vec
        trace["selected"].append(r.selected if name in ("krum", "multikrum", "bulyan") or c["rkrum_m"] else None)
        trace["excluded"].append(r.info.get("excluded"))
        if not np.all(np.isfinite(w)):
            return {"status": "diverged", "round": rnd, "trace": trace}
    model.set_weights(unflat(w, template))
    p = model.predict_proba(data.X_test)
    p = p[:, 1] if p.ndim == 2 else p
    if not np.all(np.isfinite(p)):
        return {"status": "diverged", "round": c["rounds"], "trace": trace}
    out = {"status": "ok", "metrics": metrics(p, data.meta, c["threshold"], data.ttd), "trace": trace,
           "byz_static": byz if c["set"] == "static" else None, "valid_regime": valid,
           "dp_sigma": c["dp_sigma"]}
    if name == "repgate" and getattr(agg, "use_ledger", False):
        out["ledger_models"] = len(agg.ledger.view().models)
    return out

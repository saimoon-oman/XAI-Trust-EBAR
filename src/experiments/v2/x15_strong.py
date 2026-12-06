"""X15 (exploratory, docs/preregistration.md "X15-X19"): explanation shopping against strong and medium detectors.

    python -m experiments.v2.x15_strong --dataset uav_nidd --seed 0 [--procs 4]   # one cell (Kaggle job unit)
    python -m experiments.v2.x15_strong --smoke                                   # uav_nidd seed 0, 6 windows, small budgets
    python -m experiments.v2.x15_strong --merge                                   # raw -> results/v2/tables/summary_x15*.csv

E1 protocol (configs/e1.yaml) on D10 (uav_nidd) and D9 (rflymad): same model recipe, pool, reference, approved
backgrounds, M, budgets and top-3 rule. Baseline attacks S1-S4 use E1's semantics (models_v2/audit.shopping). EBAR rows
use the approved configs with the new seed rule (one seed per configuration). Each window has its own Generator
PCG64([seed, 15, window]) so windows can run in parallel; pool, reference background, approved configs and the window
draw come from E1's stream PCG64([seed, 1]). X15b (seeds 0-2, first 100 windows): S2 and S12 anytime at 10/100/1,000.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from audit import ebar, shopping as sh
from audit.canon import canon_array, dequantise

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "v2" / "raw" / "x15"
TABLES = ROOT / "results" / "v2" / "tables"
DATASETS = ("uav_nidd", "rflymad")
BUDGETS = (10, 100, 1000)
TOP_K = 3
B_SEEDS, B_WINDOWS = (0, 1, 2), 100


def margin(ref: np.ndarray) -> float:
    a = np.sort(np.abs(ref))[::-1]
    return float((a[0] - a[1]) / a.sum()) if a.sum() > 0 else 0.0


def _ebar_rows(model, x, approved_v2, j, ref, n_cfg):
    xq = dequantise(canon_array(x))
    objs = []
    for cfg, cid, bg in approved_v2:
        phi = ebar.explain(model, xq, dequantise(canon_array(bg)), cfg, ebar.seed_for(cfg, cid, "-", 0))
        objs.append(sh.objective(phi, j, ref))
    return {str(n): {"rank": max(objs[:n])[0], "kendall": max(objs[:n])[1]} for n in n_cfg}


def _anytime(model, x, bg0, pool, cfg0, seed0, j, ref, rng, budget):
    Ms = (10, 25, 50)
    s2 = [sh.objective(sh.explain_det(model, x, bg0, Ms[k % 3], int(rng.integers(2 ** 63))), j, ref) for k in range(budget)]
    bg = np.array(bg0, float)
    best = sh.objective(sh.explain_det(model, x, bg, cfg0["M"], seed0), j, ref)
    s12 = [best]
    while len(s12) < budget:
        cand = bg.copy()
        cand[int(rng.integers(len(cand)))] = pool[int(rng.integers(len(pool)))]
        o = sh.objective(sh.explain_det(model, x, cand, Ms[len(s12) % 3], int(rng.integers(2 ** 63))), j, ref)
        s12.append(o)
        if o > best:
            bg, best = cand, o
    out = {}
    for name, objs in (("S2", s2), ("S12", s12)):
        run = None
        out[name] = {}
        for i, o in enumerate(objs, start=1):
            run = o if run is None or o > run else run
            if i in budgets_marks(budget):
                out[name][str(i)] = {"rank": run[0], "kendall": run[1]}
    return out


def budgets_marks(budget):
    return {b for b in BUDGETS if b <= budget}


def _window_job(args):
    (model, alts, x, uav, ctr, ref_bg, pool, approved_v1, approved_v2, c, rng_seed, do_b, b_budget) = args
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    d = len(x)
    t0 = time.perf_counter()
    ref = sh.reference_phi(model, x, ref_bg, seed=int(rng.integers(2 ** 31)),
                           npermutations=max(1, c["reference"]["max_evals"] // (2 * d + 1)))
    j = int(np.argmax(np.abs(ref)))
    cfg0, cid0, bg0 = approved_v1[0]
    seed_t = ebar.derive_seed(cid0, uav, ctr)                    # E1 baseline semantics
    honest = sh.explain_det(model, x, bg0, cfg0["M"], seed_t)
    res = {"none": sh._shop(honest, j, ref, 1, time.perf_counter())}
    res["S1"] = sh.s1_background(model, x, bg0, pool, cfg0["M"], seed_t, j, ref, c["budgets"]["S1"], rng)
    res["S2"] = sh.s2_seed(model, x, bg0, j, ref, c["budgets"]["S2"], rng, Ms=tuple(c["budgets"]["S2_Ms"]))
    res["S3"] = sh.s3_model(alts, x, bg0, cfg0["M"], seed_t, j, ref)
    res["S4"] = sh.s4_explainer(model, x, bg0, cfg0["M"], seed_t, j, ref, rng)
    out = {"uav": uav, "top1": j, "margin": margin(ref),
           "v1": {a: {"rank": r.rank, "kendall": r.kendall} for a, r in res.items()},
           "ebar": _ebar_rows(model, x, approved_v2, j, ref, c["n_cfg"])}
    if do_b:
        out["b"] = _anytime(model, x, bg0, pool, cfg0, seed_t, j, ref, rng, b_budget)
    out["s"] = round(time.perf_counter() - t0, 2)
    return out


def run_cell(dataset: str, seed: int, n_windows: int | None, procs: int, b_budget: int = max(BUDGETS)) -> Path:
    from experiments.v2.e1_shopping import approved_configs, config
    from experiments.v2.models_v2 import fedavg_models, load_dataset
    from experiments.v2.x9b_seed_rule import v2_configs
    c, chash = config()
    t0 = time.perf_counter()
    ds = load_dataset(dataset)
    R = c["model"]["rounds"]
    models = fedavg_models(dataset, seed, rounds=R, snapshots=tuple(c["model"]["alt_rounds"]) + (R,))
    real = models[R]
    alts = [models[r] for r in c["model"]["alt_rounds"]]
    alts.append(fedavg_models(dataset, seed, rounds=R, snapshots=(R,), aggregator=c["model"]["alt_aggregator"])[R])
    rng = np.random.Generator(np.random.PCG64([seed, 1]))
    pool = ds["X_train"][rng.choice(len(ds["X_train"]), size=min(c["explainer"]["pool_size"], len(ds["X_train"])), replace=False)]
    ref_bg = ds["X_train"][rng.choice(len(ds["X_train"]), size=c["reference"]["background_size"], replace=False)]
    approved = approved_configs(pool, c["explainer"]["M"], c["explainer"]["background_size"], max(c["n_cfg"]), seed)
    approved_v2 = v2_configs(approved)
    p = real.predict_p(ds["X_test"])
    y = ds["test_meta"]["label"].to_numpy().astype(int)
    yhat = (p >= c["flag_threshold"]).astype(int)
    tp, fp, fn = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 1) & (y == 0)).sum()), int(((yhat == 0) & (y == 1)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    flagged = np.flatnonzero(p >= c["flag_threshold"])
    n = n_windows or c["n_windows"]
    pick = np.sort(rng.choice(flagged, size=min(c["n_windows"], len(flagged)), replace=False))[:n]
    do_b_seed = seed in B_SEEDS
    jobs = []
    for k, i in enumerate(pick):
        uav, ctr = str(ds["test_meta"].iloc[i]["flight_id"]), int(i) + 1
        jobs.append((real, alts, ds["X_test"][i], uav, ctr, ref_bg, pool, approved, approved_v2, c,
                     [seed, 15, int(i)], do_b_seed and k < B_WINDOWS, b_budget))
    with get_context("fork").Pool(procs) as P:
        outs = P.map(_window_job, jobs, chunksize=1)
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{dataset}_s{seed}.jsonl"
    f.write_text("".join(json.dumps(dict(o, dataset=dataset, seed=seed, window=int(i))) + "\n" for i, o in zip(pick, outs)))
    (RAW / f"{dataset}_s{seed}.meta.json").write_text(json.dumps({
        "e1_config_hash": chash, "dataset": dataset, "seed": seed, "n_features": int(ds["X_test"].shape[1]),
        "n_flagged": int(len(flagged)), "n_windows": len(outs), "test_f1": f1, "b_budget": b_budget,
        "seconds": round(time.perf_counter() - t0, 1)}) + "\n")
    return f


def merge() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, brows = [], []
    for f in sorted(RAW.glob("*_s*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        meta = json.loads(f.with_name(f.name.replace(".jsonl", ".meta.json")).read_text())
        base = {"dataset": meta["dataset"], "seed": meta["seed"], "n_windows": len(recs), "test_f1": meta["test_f1"],
                "n_features": meta["n_features"], "margin_median": float(np.median([r["margin"] for r in recs]))}
        for a in ("none", "S1", "S2", "S3", "S4"):
            rows.append(dict(base, version="v1", attack=a, n_cfg="", ASR=float(np.mean([r["v1"][a]["rank"] > TOP_K for r in recs]))))
        for nc in recs[0]["ebar"]:
            rows.append(dict(base, version="ebar_v2rule", attack="best_of_approved", n_cfg=int(nc),
                             ASR=float(np.mean([r["ebar"][nc]["rank"] > TOP_K for r in recs]))))
        rows.append(dict(base, version="ebar_v2rule", attack="S3", n_cfg=1, ASR=0.0))   # model swap: registry rejects
        rb = [r for r in recs if "b" in r]
        for a in ("S2", "S12"):
            for b in BUDGETS:
                v = [r["b"][a][str(b)]["rank"] > TOP_K for r in rb if str(b) in r["b"][a]]
                if v:
                    brows.append(dict(dataset=meta["dataset"], seed=meta["seed"], attack=a, budget=b, n_windows=len(v), ASR=float(np.mean(v))))
    df, db = pd.DataFrame(rows), pd.DataFrame(brows)
    if RAW.name == "x15":
        df.to_csv(TABLES / "summary_x15a.csv", index=False)
        db.to_csv(TABLES / "summary_x15b.csv", index=False)
    return df, db


def main(argv=None) -> int:
    global RAW
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n-windows", type=int)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(argv)
    if a.smoke:
        RAW = RAW.parent / "x15_smoke"
        print(run_cell("uav_nidd", 0, 6, a.procs, b_budget=20))
        a.merge = True
    elif a.dataset:
        print(run_cell(a.dataset, a.seed, a.n_windows, a.procs))
    if a.merge:
        df, db = merge()
        print(df.groupby(["dataset", "version", "n_cfg", "attack"], dropna=False).ASR.mean().round(3).to_string())
        if len(db):
            print(db.groupby(["dataset", "attack", "budget"]).ASR.mean().unstack().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

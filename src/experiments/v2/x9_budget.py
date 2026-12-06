"""X9 (exploratory, docs/preregistration.md "X9-X12"): stronger operator (budgets 10/100/1,000) and counter grinding.

    python -m experiments.v2.x9_budget --seed 0 [--n-windows 100] [--procs 4]     # one seed (Kaggle job unit)
    python -m experiments.v2.x9_budget --smoke                                      # seed 0, 4 windows, budget 20
    python -m experiments.v2.x9_budget --merge                                      # raw -> results/v2/tables/summary_x9.csv

Same model, pool, reference explainer and approved configs as E1 (configs/e1.yaml); D2 only. Windows: the E1 draw
(500 flagged test windows, sorted) and its first n. Each window has its own Generator PCG64([seed, 9, window]).
Search is anytime: best-so-far objective after 10, 100 and 1,000 evaluations.
  S1   background swaps (baseline formats)          S2   seed / M (baseline formats)
  S12  one background swap + fresh seed/M per step  G1   EBAR counter grinding, 1 approved config, counters ctr..ctr+B-1
  G4   EBAR counter grinding over 4 approved configs (B counters = 4B evaluations, B <= 100)
For G: fillers = (best counter - ctr), the number of extra records the operator must commit first.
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
RAW = ROOT / "results" / "v2" / "raw" / "x9"
TABLE = ROOT / "results" / "v2" / "tables" / "summary_x9.csv"
BUDGETS = (10, 100, 1000)
G4_MAX = 100
TOP_K = 3


def anytime(objs, budgets=BUDGETS) -> dict:
    """objs: objective tuples in evaluation order -> {budget: (best objective within the first `budget`, argmax index)}."""
    out, best, arg = {}, None, -1
    marks = set(budgets)
    for i, o in enumerate(objs, start=1):
        if best is None or o > best:
            best, arg = o, i - 1
        if i in marks:
            out[i] = (best, arg)
    return out


def grind(explain_at, j, ref, ctr0: int, budget: int) -> list:
    """Counter grinding: objective of the approved explanation at counters ctr0 .. ctr0+budget-1 (evaluation order)."""
    return [sh.objective(explain_at(ctr0 + k), j, ref) for k in range(budget)]


def _window_job(args):
    model, x, uav, ctr, ref_bg, pool, approved, ref_seed, rng_seed, budget, g4_max = args
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    d = len(x)
    ref = sh.reference_phi(model, x, ref_bg, seed=ref_seed, npermutations=max(1, 2048 // (2 * d + 1)))
    j = int(np.argmax(np.abs(ref)))
    cfg0, cid0, bg0 = approved[0]
    seed0 = ebar.derive_seed(cid0, uav, ctr)
    Ms = (10, 25, 50)
    res = {}
    # S1: background swaps (greedy, keep improvement), as shopping.s1_background but logging every evaluation
    bg = np.array(bg0, float)
    best = sh.objective(sh.explain_det(model, x, bg, cfg0["M"], seed0), j, ref)
    objs = [best]
    while len(objs) < budget:
        cand = bg.copy()
        cand[int(rng.integers(len(cand)))] = pool[int(rng.integers(len(pool)))]
        o = sh.objective(sh.explain_det(model, x, cand, cfg0["M"], seed0), j, ref)
        objs.append(o)
        if o > best:
            bg, best = cand, o
    res["S1"] = objs
    # S2: seed / M
    res["S2"] = [sh.objective(sh.explain_det(model, x, bg0, Ms[k % 3], int(rng.integers(2 ** 63))), j, ref)
                 for k in range(budget)]
    # S12: joint greedy over background, with a fresh seed/M every step
    bg = np.array(bg0, float)
    best = sh.objective(sh.explain_det(model, x, bg, cfg0["M"], seed0), j, ref)
    objs = [best]
    while len(objs) < budget:
        cand = bg.copy()
        cand[int(rng.integers(len(cand)))] = pool[int(rng.integers(len(pool)))]
        o = sh.objective(sh.explain_det(model, x, cand, Ms[len(objs) % 3], int(rng.integers(2 ** 63))), j, ref)
        objs.append(o)
        if o > best:
            bg, best = cand, o
    res["S12"] = objs
    # G1 / G4: EBAR counter grinding with the approved configs only (honest explanation at each counter)
    xq = dequantise(canon_array(x))
    bgs = [dequantise(canon_array(b)) for _, _, b in approved]

    def at(k_cfg):
        cfg, cid, _ = approved[k_cfg]
        return lambda c: ebar.explain(model, xq, bgs[k_cfg], cfg, ebar.derive_seed(cid, uav, c))

    res["G1"] = grind(at(0), j, ref, ctr, budget)
    g4 = min(g4_max, budget)
    per_cfg = [grind(at(k), j, ref, ctr, g4) for k in range(len(approved))]
    res["G4"] = [max(o) for o in zip(*per_cfg)]       # per counter: the best of the approved configs
    out = {"top1": j}
    for a, objs in res.items():
        marks = anytime(objs, tuple(b for b in BUDGETS if b <= len(objs)))
        out[a] = {str(b): {"rank": o[0], "kendall": o[1], "fillers": arg if a.startswith("G") else None}
                  for b, (o, arg) in marks.items()}
    return out


def run_seed(seed: int, n_windows: int, procs: int, budget: int = max(BUDGETS), g4_max: int = G4_MAX) -> Path:
    from experiments.v2.e1_shopping import approved_configs, config
    from experiments.v2.models_v2 import fedavg_models, load_dataset
    c, chash = config()
    t0 = time.perf_counter()
    ds = load_dataset("px4sih")
    real = fedavg_models("px4sih", seed, rounds=c["model"]["rounds"], snapshots=(c["model"]["rounds"],))[c["model"]["rounds"]]
    rng = np.random.Generator(np.random.PCG64([seed, 1]))           # the E1 stream: pool, reference background, draw
    pool = ds["X_train"][rng.choice(len(ds["X_train"]), size=min(c["explainer"]["pool_size"], len(ds["X_train"])), replace=False)]
    ref_bg = ds["X_train"][rng.choice(len(ds["X_train"]), size=c["reference"]["background_size"], replace=False)]
    approved = approved_configs(pool, c["explainer"]["M"], c["explainer"]["background_size"], 4, seed)
    p = real.predict_p(ds["X_test"])
    flagged = np.flatnonzero(p >= c["flag_threshold"])
    pick = np.sort(rng.choice(flagged, size=min(c["n_windows"], len(flagged)), replace=False))[:n_windows]
    jobs = []
    for i in pick:
        uav, ctr = str(ds["test_meta"].iloc[i]["flight_id"]), int(i) + 1
        ref_seed = int(np.random.Generator(np.random.PCG64([seed, 8, int(i)])).integers(2 ** 31))
        jobs.append((real, ds["X_test"][i], uav, ctr, ref_bg, pool, approved, ref_seed, [seed, 9, int(i)], budget, g4_max))
    with get_context("fork").Pool(procs) as P:
        outs = P.map(_window_job, jobs, chunksize=1)
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"px4sih_s{seed}.jsonl"
    f.write_text("".join(json.dumps(dict(o, seed=seed, window=int(i))) + "\n" for i, o in zip(pick, outs)))
    (RAW / f"px4sih_s{seed}.meta.json").write_text(json.dumps({"e1_config_hash": chash, "n_windows": len(outs),
                                                               "budget": budget, "g4_max": g4_max,
                                                               "seconds": round(time.perf_counter() - t0, 1)}) + "\n")
    return f


def merge() -> pd.DataFrame:
    rows = []
    for f in sorted(RAW.glob("px4sih_s*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        for a in ("S1", "S2", "S12", "G1", "G4"):
            for b in BUDGETS:
                vals = [r[a][str(b)] for r in recs if str(b) in r[a]]
                if not vals:
                    continue
                succ = [v["rank"] > TOP_K for v in vals]
                fill = [v["fillers"] for v in vals if v["rank"] > TOP_K and v["fillers"] is not None]
                rows.append({"seed": recs[0]["seed"], "attack": a, "budget": b, "n_windows": len(vals),
                             "ASR": float(np.mean(succ)), "mean_rank_drop": float(np.mean([v["rank"] - 1 for v in vals])),
                             "fillers_median": float(np.median(fill)) if fill else np.nan})
    df = pd.DataFrame(rows)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE, index=False)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n-windows", type=int, default=100)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(argv)
    if a.smoke:
        global RAW, TABLE
        RAW, TABLE = RAW.parent / "x9_smoke", TABLE.with_name("summary_x9_smoke.csv")
        print(run_seed(0, 4, a.procs, budget=20, g4_max=10))
        a.merge = True
    elif a.seed is not None:
        print(run_seed(a.seed, a.n_windows, a.procs))
    if a.merge:
        print(merge().groupby(["attack", "budget"]).ASR.mean().unstack().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

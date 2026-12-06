"""X20 (exploratory, docs/preregistration.md "X20"): explainer sample size M and EBAR's seed variance.

    python -m experiments.v2.x20_m_sweep --dataset px4sih --seed 0 [--procs 4]   # one cell (Kaggle job unit)
    python -m experiments.v2.x20_m_sweep --smoke                                 # rflymad seed 0, 6 windows
    python -m experiments.v2.x20_m_sweep --merge                                 # raw -> results/v2/tables/summary_x20*.csv

E1 protocol (configs/e1.yaml) on D2 (px4sih), D9 (rflymad), D10 (uav_nidd): same model recipe, pool, reference and
window draw (E1 stream PCG64([seed, 1])). The first E1 approved configuration (background, method, library) is
re-registered with M in MS under the new seed rule (one seed per configuration). Per window and M: the honest
explanation (fresh seed per window, as E1/X15) and the EBAR explanation (the configuration's seed). Each window has its
own Generator PCG64([seed, 20, window]). Success: the reference top-1 feature leaves the top 3.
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
RAW = ROOT / "results" / "v2" / "raw" / "x20"
TABLES = ROOT / "results" / "v2" / "tables"
DATASETS = ("px4sih", "rflymad", "uav_nidd")
MS = (32, 128, 512)
TOP_K = 3


def m_configs(cfg0: dict) -> list[tuple[int, dict, str, int]]:
    """The first approved configuration re-registered at each M (new seed rule): (M, cfg, cfgId, seed)."""
    out = []
    for m in MS:
        c = ebar.explainer_config(M=m, h_bg=cfg0["hBg"], lib_hash=cfg0["libHash"], valid_from_ms=cfg0["validFrom"],
                                  valid_to_ms=cfg0["validTo"], seed_rule=ebar.SEED_RULE_V2)
        cid = ebar.cfg_id(c)
        out.append((m, c, cid, ebar.seed_for(c, cid, "-", 0)))
    return out


def _window_job(args):
    model, x, ref_bg, bg0, mcfgs, c, rng_seed = args
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    d = len(x)
    ref = sh.reference_phi(model, x, ref_bg, seed=int(rng.integers(2 ** 31)),
                           npermutations=max(1, c["reference"]["max_evals"] // (2 * d + 1)))
    j = int(np.argmax(np.abs(ref)))
    xq, bgq = dequantise(canon_array(x)), dequantise(canon_array(bg0))
    out = {"top1": j}
    for m, cfg, _, seed in mcfgs:
        t0 = time.perf_counter()
        honest = sh.explain_det(model, x, bg0, m, int(rng.integers(2 ** 63)))
        t1 = time.perf_counter()
        eb = ebar.explain(model, xq, bgq, cfg, seed)
        out[str(m)] = {"honest": sh.rank_of(honest, j), "ebar": sh.rank_of(eb, j), "s": round(t1 - t0, 4)}
    return out


def run_cell(dataset: str, seed: int, n_windows: int | None, procs: int) -> Path:
    from experiments.v2.e1_shopping import approved_configs, config
    from experiments.v2.models_v2 import fedavg_models, load_dataset
    c, chash = config()
    t0 = time.perf_counter()
    ds = load_dataset(dataset)
    R = c["model"]["rounds"]
    real = fedavg_models(dataset, seed, rounds=R, snapshots=(R,))[R]
    rng = np.random.Generator(np.random.PCG64([seed, 1]))           # E1 stream: pool, reference bg, configs, windows
    pool = ds["X_train"][rng.choice(len(ds["X_train"]), size=min(c["explainer"]["pool_size"], len(ds["X_train"])), replace=False)]
    ref_bg = ds["X_train"][rng.choice(len(ds["X_train"]), size=c["reference"]["background_size"], replace=False)]
    approved = approved_configs(pool, c["explainer"]["M"], c["explainer"]["background_size"], max(c["n_cfg"]), seed)
    cfg0, _, bg0 = approved[0]
    mcfgs = m_configs(cfg0)
    p = real.predict_p(ds["X_test"])
    flagged = np.flatnonzero(p >= c["flag_threshold"])
    n = n_windows or c["n_windows"]
    pick = np.sort(rng.choice(flagged, size=min(c["n_windows"], len(flagged)), replace=False))[:n]
    jobs = [(real, ds["X_test"][i], ref_bg, bg0, mcfgs, c, [seed, 20, int(i)]) for i in pick]
    with get_context("fork").Pool(procs) as P:
        outs = P.map(_window_job, jobs, chunksize=1)
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{dataset}_s{seed}.jsonl"
    f.write_text("".join(json.dumps(dict(o, dataset=dataset, seed=seed, window=int(i))) + "\n" for i, o in zip(pick, outs)))
    (RAW / f"{dataset}_s{seed}.meta.json").write_text(json.dumps({
        "e1_config_hash": chash, "dataset": dataset, "seed": seed, "n_windows": len(outs),
        "cfg_ids": {str(m): cid for m, _, cid, _ in mcfgs}, "seconds": round(time.perf_counter() - t0, 1)}) + "\n")
    return f


def merge() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for f in sorted(RAW.glob("*_s*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        meta = json.loads(f.with_name(f.name.replace(".jsonl", ".meta.json")).read_text())
        for m in MS:
            rows.append({"dataset": meta["dataset"], "seed": meta["seed"], "M": m, "n_windows": len(recs),
                         "honest": float(np.mean([r[str(m)]["honest"] > TOP_K for r in recs])),
                         "ebar": float(np.mean([r[str(m)]["ebar"] > TOP_K for r in recs])),
                         "explain_s_median": float(np.median([r[str(m)]["s"] for r in recs]))})
    df = pd.DataFrame(rows)
    g = df.groupby(["dataset", "M"])
    summ = g.agg(seeds=("seed", "count"), honest_pct=("honest", lambda v: 100 * v.mean()),
                 ebar_pct=("ebar", lambda v: 100 * v.mean()), ebar_sd_pct=("ebar", lambda v: 100 * v.std(ddof=1)),
                 ebar_min_pct=("ebar", lambda v: 100 * v.min()), ebar_max_pct=("ebar", lambda v: 100 * v.max()),
                 honest_sd_pct=("honest", lambda v: 100 * v.std(ddof=1)),
                 explain_ms_median=("explain_s_median", lambda v: 1000 * v.median())).reset_index()
    summ["gap_pts"] = summ.ebar_pct - summ.honest_pct
    if RAW.name == "x20":
        df.to_csv(TABLES / "x20_m_sweep.csv", index=False)
        summ.to_csv(TABLES / "summary_x20.csv", index=False)
    return df, summ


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
        RAW = RAW.parent / "x20_smoke"
        print(run_cell("rflymad", 0, 6, a.procs))
        a.merge = True
    elif a.dataset:
        print(run_cell(a.dataset, a.seed, a.n_windows, a.procs))
    if a.merge:
        _, summ = merge()
        print(summ.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

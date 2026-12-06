"""E1: explanation-shopping attack success by audit version (P06.3).

    python -m experiments.v2.e1_shopping --smoke                         # 1 seed, 50 windows, all datasets
    python -m experiments.v2.e1_shopping --dataset px4sih --seed 3       # one (dataset, seed) cell (Kaggle job unit)
    python -m experiments.v2.e1_shopping --merge                         # raw JSONL -> results/v2/tables/e1_shopping.csv

Per window: reference top-1 j (seeded shap Permutation, background 500); honest explanation under the first
approved config; attacks S1-S4 (v1 semantics: any committed phi passes); EBAR residual over n_cfg approved
configs (v2: shopped phi fails RAP, model swap fails the registry; only the choice among approved configs is left).
Success = committed phi passes the version's audit AND rank(j) > top_k.
Rows: dataset, version, attack, n_cfg, seed, ASR, mean_rank_drop, mean_kendall, compute_s, n_windows, config_hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from audit import ebar, shopping as sh
from audit.canon import canon_array
from experiments.v2.models_v2 import fedavg_models, load_dataset

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = Path(__file__).resolve().parent / "configs" / "e1.yaml"
RAW = ROOT / "results" / "v2" / "raw" / "e1"
TABLE = ROOT / "results" / "v2" / "tables" / "e1_shopping.csv"


def config():
    c = yaml.safe_load(CFG_PATH.read_text())
    # config_hash (B §6): sha256 of sorted-key compact JSON of the YAML content (floats allowed here;
    # this is not an EBAR object, so audit.canon's integer-only rule does not apply)
    return c, hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def approved_configs(pool, M_list, bg_size, n, seed):
    out = []
    for k in range(n):
        rng = np.random.Generator(np.random.PCG64([seed, 77, k]))
        bg = pool[rng.choice(len(pool), size=bg_size, replace=False)]
        cfg = ebar.explainer_config(M=M_list[k % len(M_list)], h_bg=ebar.htag("bg", canon_array(bg)), lib_hash="e1",
                                    valid_from_ms=0, valid_to_ms=2 ** 53 - 1)
        out.append((cfg, ebar.cfg_id(cfg), bg))
    return out


def run_cell(dataset: str, seed: int, n_windows: int, c: dict, chash: str) -> Path:
    t_cell = time.perf_counter()
    ds = load_dataset(dataset)
    models = fedavg_models(dataset if dataset != "uav_attack" else "uav_attack", seed, rounds=c["model"]["rounds"],
                           snapshots=tuple(c["model"]["alt_rounds"]) + (c["model"]["rounds"],))
    real = models[c["model"]["rounds"]]
    alts = [models[r] for r in c["model"]["alt_rounds"]]
    alts.append(fedavg_models(dataset, seed, rounds=c["model"]["rounds"], snapshots=(c["model"]["rounds"],),
                              aggregator=c["model"]["alt_aggregator"])[c["model"]["rounds"]])
    rng = np.random.Generator(np.random.PCG64([seed, 1]))
    pool = ds["X_train"][rng.choice(len(ds["X_train"]), size=min(c["explainer"]["pool_size"], len(ds["X_train"])), replace=False)]
    ref_bg = ds["X_train"][rng.choice(len(ds["X_train"]), size=c["reference"]["background_size"], replace=False)]
    approved = approved_configs(pool, c["explainer"]["M"], c["explainer"]["background_size"], max(c["n_cfg"]), seed)
    cfg0, cid0, bg0 = approved[0]
    p = real.predict_p(ds["X_test"])
    flagged = np.flatnonzero(p >= c["flag_threshold"])
    pick = np.sort(rng.choice(flagged, size=min(n_windows, len(flagged)), replace=False))
    d = ds["X_test"].shape[1]
    ref_perm_evals = c["reference"]["max_evals"]
    rows = []
    for i in pick:
        x = ds["X_test"][i]
        meta = ds["test_meta"].iloc[i]
        uav, ctr = str(meta["flight_id"]), int(i) + 1
        t0 = time.perf_counter()
        ref = sh.reference_phi(real, x, ref_bg, seed=int(rng.integers(2 ** 31)), npermutations=max(1, ref_perm_evals // (2 * d + 1)))
        j = int(np.argmax(np.abs(ref)))
        t_ref = time.perf_counter() - t0
        seed_t = ebar.derive_seed(cid0, uav, ctr)
        honest = sh.explain_det(real, x, bg0, cfg0["M"], seed_t)
        res = {"none": sh._shop(honest, j, ref, 1, time.perf_counter())}
        res["S1"] = sh.s1_background(real, x, bg0, pool, cfg0["M"], seed_t, j, ref, c["budgets"]["S1"], rng)
        res["S2"] = sh.s2_seed(real, x, bg0, j, ref, c["budgets"]["S2"], rng, Ms=tuple(c["budgets"]["S2_Ms"]))
        res["S3"] = sh.s3_model(alts, x, bg0, cfg0["M"], seed_t, j, ref)
        res["S4"] = sh.s4_explainer(real, x, bg0, cfg0["M"], seed_t, j, ref, rng)
        v2 = {n: sh.v2_residual(real, x, approved[:n], uav, ctr, j, ref) for n in c["n_cfg"]}
        rec = {"dataset": dataset, "seed": seed, "window": int(i), "uav": uav, "p": float(p[i]), "top1": j, "ref_s": round(t_ref, 3),
               "v1": {a: {"rank": r.rank, "kendall": r.kendall, "s": round(r.seconds, 4), "evals": r.evals} for a, r in res.items()},
               "v2": {str(n): {"rank": r.rank, "kendall": r.kendall, "s": round(r.seconds, 4), "evals": r.evals} for n, r in v2.items()}}
        rows.append(rec)
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{dataset}_s{seed}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (RAW / f"{dataset}_s{seed}.meta.json").write_text(json.dumps({"config_hash": chash, "n_flagged": int(len(flagged)),
                                                                   "n_windows": len(rows), "n_features": d,
                                                                   "cell_s": round(time.perf_counter() - t_cell, 1)}) + "\n")
    return out


def merge(c: dict, chash: str) -> pd.DataFrame:
    k = c["success"]["top_k"]
    out = []
    for f in sorted(RAW.glob("*_s*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines()]
        if not recs:
            continue
        meta = json.loads(f.with_suffix("").with_suffix(".meta.json").read_text()) if f.with_suffix("").with_suffix(".meta.json").exists() else {}
        dsn, seed = recs[0]["dataset"], recs[0]["seed"]
        def agg(version, attack, n_cfg, getter, passes=True):
            vals = [getter(r) for r in recs]
            succ = [passes and v["rank"] > k for v in vals]
            out.append({"dataset": dsn, "version": version, "attack": attack, "n_cfg": n_cfg, "seed": seed,
                        "ASR": float(np.mean(succ)), "mean_rank_drop": float(np.mean([v["rank"] - 1 for v in vals])),
                        "mean_kendall": float(np.mean([v["kendall"] for v in vals])),
                        "compute_s": float(np.mean([v["s"] for v in vals])), "n_windows": len(recs),
                        "config_hash": meta.get("config_hash", chash)})
        for version in ("v0", "v1", "v1.5"):
            for a in ("none", "S1", "S2", "S3", "S4"):
                agg(version, a, "", lambda r, a=a: r["v1"][a])
        for n in c["n_cfg"]:
            agg("v2", "none", n, lambda r: r["v1"]["none"])
            for a in ("S1", "S2", "S4"):
                agg("v2", a, n, lambda r, n=n: r["v2"][str(n)])
            agg("v2", "S3", n, lambda r: r["v1"]["S3"], passes=False)  # model swap: rejected by registry / RAP
    df = pd.DataFrame(out)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE, index=False)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dataset")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n-windows", type=int)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(argv)
    c, chash = config()
    if a.smoke:
        for dsn in c["datasets"]:
            for s in c["smoke"]["seeds"]:
                print("smoke cell:", run_cell(dsn, s, c["smoke"]["n_windows"], c, chash), flush=True)
        a.merge = True
    elif a.dataset is not None:
        print("cell:", run_cell(a.dataset, a.seed, a.n_windows or c["n_windows"], c, chash), flush=True)
    if a.merge:
        df = merge(c, chash)
        piv = df.groupby(["dataset", "version", "n_cfg", "attack"], dropna=False)["ASR"].mean().unstack("attack")
        print(piv.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

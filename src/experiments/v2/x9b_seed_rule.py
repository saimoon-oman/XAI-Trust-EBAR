"""X9b (exploratory, docs/preregistration.md "X9b"): EBAR with one seed per approved config (SEED_RULE_V2).

    python -m experiments.v2.x9b_seed_rule e2                 # rebuild the E2 records under the new rule and replay them
    python -m experiments.v2.x9b_seed_rule e1 [--procs 4]     # E1 EBAR rows (n_cfg 1, 2, 4) under the new rule
    python -m experiments.v2.x9b_seed_rule grind --seed S     # G1 counter grinding and input perturbation (D2, X9 windows)
    python -m experiments.v2.x9b_seed_rule merge              # raw -> results/v2/tables/summary_x9b_*.csv

E1 part: same models, pool, approved backgrounds and M as E1 (configs/e1.yaml); the configs differ only in seedRule. The
window draw is recomputed and checked against the frozen E1 raw file; the frozen reference top-1 feature is reused.
Grind part: X9's windows and X9's reference top-1 (results/v2/raw/x9). G1: the seed of every counter ctr..ctr+999 is
computed and checked to be one value, so the explanation (and the objective) is the same at every counter. P: per try,
1-3 random features change by one quantum (1e-6, random sign); the operator keeps the best of B = 10 / 100 tries.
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
RAW = ROOT / "results" / "v2" / "raw" / "x9b"
TABLES = ROOT / "results" / "v2" / "tables"
E1RAW = ROOT / "results" / "v2" / "raw" / "e1"
X9RAW = ROOT / "results" / "v2" / "raw" / "x9"
TOP_K, QUANTUM = 3, 1e-6


def v2_configs(approved):
    """The E1 approved configs with the new seed rule (same background and M)."""
    out = []
    for cfg, _, bg in approved:
        c = ebar.explainer_config(M=cfg["M"], h_bg=cfg["hBg"], lib_hash=cfg["libHash"], valid_from_ms=cfg["validFrom"],
                                  valid_to_ms=cfg["validTo"], seed_rule=ebar.SEED_RULE_V2)
        out.append((c, ebar.cfg_id(c), bg))
    return out


# ------------------------------------------------------------------ E2
def run_e2() -> dict:
    from audit.cas import CAS
    from audit.model_io import ScoringModel
    from experiments.v2.e2_rap_local import OUT as E2, replay_dir
    out_dir = RAW / "e2_v2rule"
    src = CAS(E2 / "cas")
    reg = json.loads((E2 / "registry.json").read_text())
    (model_id, entry), = reg["models"].items()
    (_, cfg1), = reg["cfgs"].items()
    cfg = ebar.explainer_config(M=cfg1["M"], h_bg=cfg1["hBg"], lib_hash=cfg1["libHash"], valid_from_ms=cfg1["validFrom"],
                                valid_to_ms=cfg1["validTo"], seed_rule=ebar.SEED_RULE_V2)
    cid = ebar.cfg_id(cfg)
    dst = CAS(out_dir / "cas")
    theta = src.get_tagged(model_id, "theta")
    bgobj = src.get_tagged(cfg["hBg"], "bg")
    dst.put_tagged("theta", theta)
    dst.put_tagged("bg", bgobj)
    model, bg = ScoringModel.from_theta(theta), dequantise(bgobj)
    recs = []
    for r in (json.loads(l) for l in (E2 / "records.jsonl").read_text().splitlines()):
        recs.append(ebar.build_record(dst, uav_id=r["uavId"], ctr=r["ctr"], ts_client_ms=r["tsClient"],
                                      window=dequantise(src.get_tagged(r["hWin"], "win")), model=model, model_id=model_id,
                                      rnd=entry["round"], agg_id=entry["aggId"], cfg=cfg, cfg_id=cid, bg=bg))
    (out_dir / "records.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    (out_dir / "registry.json").write_text(json.dumps({"models": reg["models"], "cfgs": {cid: cfg}}, sort_keys=True, indent=1) + "\n")
    s = replay_dir(out_dir, "venv_v2rule")
    s["cfg_id"], s["seed_rule"] = cid, cfg["seedRule"]
    s["distinct_seeds"] = len({ebar.seed_for(cfg, cid, r["uavId"], r["ctr"]) for r in recs})
    (RAW / "e2_v2rule.json").write_text(json.dumps(s, indent=1) + "\n")
    return s


# ------------------------------------------------------------------ E1
def _e1_window(args):
    model, x, uav, ctr, approved2, j = args
    xq = dequantise(canon_array(x))
    ranks = [sh.rank_of(ebar.explain(model, xq, dequantise(canon_array(bg)), cfg, ebar.seed_for(cfg, cid, uav, ctr)), j)
             for cfg, cid, bg in approved2]
    return ranks


def run_e1_cell(dataset: str, seed: int, procs: int) -> Path:
    from experiments.v2.e1_shopping import approved_configs, config
    from experiments.v2.models_v2 import fedavg_models, load_dataset
    c, chash = config()
    t0 = time.perf_counter()
    frozen = [json.loads(l) for l in (E1RAW / f"{dataset}_s{seed}.jsonl").read_text().splitlines() if l.strip()]
    ds = load_dataset(dataset)
    real = fedavg_models(dataset, seed, rounds=c["model"]["rounds"], snapshots=(c["model"]["rounds"],))[c["model"]["rounds"]]
    rng = np.random.Generator(np.random.PCG64([seed, 1]))
    pool = ds["X_train"][rng.choice(len(ds["X_train"]), size=min(c["explainer"]["pool_size"], len(ds["X_train"])), replace=False)]
    rng.choice(len(ds["X_train"]), size=c["reference"]["background_size"], replace=False)       # ref_bg draw (unused here)
    approved2 = v2_configs(approved_configs(pool, c["explainer"]["M"], c["explainer"]["background_size"], max(c["n_cfg"]), seed))
    flagged = np.flatnonzero(real.predict_p(ds["X_test"]) >= c["flag_threshold"])
    pick = np.sort(rng.choice(flagged, size=min(c["n_windows"], len(flagged)), replace=False))
    if [int(i) for i in pick] != [r["window"] for r in frozen]:
        raise RuntimeError(f"{dataset} s{seed}: window draw differs from the frozen E1 raw file")
    jobs = [(real, ds["X_test"][i], str(ds["test_meta"].iloc[i]["flight_id"]), int(i) + 1, approved2, r["top1"])
            for i, r in zip(pick, frozen)]
    with get_context("fork").Pool(procs) as P:
        outs = P.map(_e1_window, jobs, chunksize=4)
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"e1_{dataset}_s{seed}.jsonl"
    f.write_text("".join(json.dumps({"window": int(i), "top1": r["top1"], "ranks_v2rule": o,
                                     "frozen_v2": {n: r["v2"][n]["rank"] for n in r["v2"]}}) + "\n"
                         for i, r, o in zip(pick, frozen, outs)))
    (RAW / f"e1_{dataset}_s{seed}.meta.json").write_text(json.dumps({"e1_config_hash": chash, "n_windows": len(outs),
                                                                      "cfg_ids": [cid for _, cid, _ in approved2],
                                                                      "seconds": round(time.perf_counter() - t0, 1)}) + "\n")
    return f


# ------------------------------------------------------------------ grinding under the new rule
def _grind_window(args):
    model, x, uav, ctr, approved2, j, rng_seed, budget = args
    cfg, cid, bg = approved2[0]
    bgq = dequantise(canon_array(bg))
    seeds = {ebar.seed_for(cfg, cid, uav, ctr + k) for k in range(1000)}
    if len(seeds) != 1:
        raise RuntimeError("v2 seed depends on the counter")
    seed = seeds.pop()
    xq = dequantise(canon_array(x))
    honest = sh.rank_of(ebar.explain(model, xq, bgq, cfg, seed), j)
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    ranks = []
    for _ in range(budget):
        xp = xq.copy()
        feats = rng.choice(len(xq), size=int(rng.integers(1, 4)), replace=False)
        xp[feats] += QUANTUM * rng.choice([-1.0, 1.0], size=len(feats))
        xp = dequantise(canon_array(xp))
        ranks.append(sh.rank_of(ebar.explain(model, xp, bgq, cfg, seed), j))
    return {"honest_rank": honest, "perturb_ranks": ranks}


def run_grind(seed: int, procs: int, budget: int = 100) -> Path:
    from experiments.v2.e1_shopping import approved_configs, config
    from experiments.v2.models_v2 import fedavg_models, load_dataset
    c, chash = config()
    t0 = time.perf_counter()
    x9 = [json.loads(l) for l in (X9RAW / f"px4sih_s{seed}.jsonl").read_text().splitlines() if l.strip()]
    ds = load_dataset("px4sih")
    real = fedavg_models("px4sih", seed, rounds=c["model"]["rounds"], snapshots=(c["model"]["rounds"],))[c["model"]["rounds"]]
    rng = np.random.Generator(np.random.PCG64([seed, 1]))
    pool = ds["X_train"][rng.choice(len(ds["X_train"]), size=min(c["explainer"]["pool_size"], len(ds["X_train"])), replace=False)]
    approved2 = v2_configs(approved_configs(pool, c["explainer"]["M"], c["explainer"]["background_size"], 4, seed))
    jobs = [(real, ds["X_test"][r["window"]], str(ds["test_meta"].iloc[r["window"]]["flight_id"]), r["window"] + 1,
             approved2, r["top1"], [seed, 10, r["window"]], budget) for r in x9]
    with get_context("fork").Pool(procs) as P:
        outs = P.map(_grind_window, jobs, chunksize=1)
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"grind_px4sih_s{seed}.jsonl"
    f.write_text("".join(json.dumps(dict(o, window=r["window"], top1=r["top1"],
                                         x9_G1={b: r["G1"][b]["rank"] for b in r["G1"]})) + "\n" for r, o in zip(x9, outs)))
    (RAW / f"grind_px4sih_s{seed}.meta.json").write_text(json.dumps({"e1_config_hash": chash, "n_windows": len(outs),
                                                                       "budget": budget,
                                                                       "seconds": round(time.perf_counter() - t0, 1)}) + "\n")
    return f


# ------------------------------------------------------------------ merge
def merge() -> dict:
    out = {}
    rows = []
    for f in sorted(RAW.glob("e1_*_s*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        ds, seed = f.stem[3:].rsplit("_s", 1)
        for n in (1, 2, 4):
            new = [max(r["ranks_v2rule"][:n]) for r in recs]          # the operator keeps the best approved config
            old = [r["frozen_v2"][str(n)] for r in recs]
            rows.append({"dataset": ds, "seed": int(seed), "n_cfg": n, "n_windows": len(recs),
                         "ASR_v2rule": float(np.mean([k > TOP_K for k in new])),
                         "ASR_v1rule_frozen": float(np.mean([k > TOP_K for k in old]))})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(TABLES / "summary_x9b_e1.csv", index=False)
        out["e1"] = df.groupby(["dataset", "n_cfg"])[["ASR_v1rule_frozen", "ASR_v2rule"]].mean().round(4)
    rows = []
    for f in sorted(RAW.glob("grind_px4sih_s*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        seed = int(f.stem.rsplit("_s", 1)[1])
        for b in (10, 100, 1000):
            rows.append({"seed": seed, "attack": "G1", "budget": b, "n_windows": len(recs),
                         "ASR_v2rule": float(np.mean([r["honest_rank"] > TOP_K for r in recs])),
                         "ASR_v1rule_x9": float(np.mean([r["x9_G1"][str(b)] > TOP_K for r in recs]))})
        for b in (10, 100):
            rows.append({"seed": seed, "attack": "P", "budget": b, "n_windows": len(recs),
                         "ASR_v2rule": float(np.mean([max([r["honest_rank"]] + r["perturb_ranks"][:b]) > TOP_K for r in recs])),
                         "ASR_v1rule_x9": np.nan})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(TABLES / "summary_x9b_grind.csv", index=False)
        out["grind"] = df.groupby(["attack", "budget"])[["ASR_v1rule_x9", "ASR_v2rule"]].mean().round(4)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=["e2", "e1", "grind", "merge"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--datasets", default="px4sih,uav_attack,synthetic")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    if a.part == "e2":
        print(json.dumps(run_e2()))
    elif a.part == "e1":
        lo, hi = (int(v) for v in a.seeds.split("-"))
        for d in a.datasets.split(","):
            for s in range(lo, hi + 1):
                if not (RAW / f"e1_{d}_s{s}.jsonl").exists():
                    print(run_e1_cell(d, s, a.procs), flush=True)
    elif a.part == "grind":
        print(run_grind(a.seed, a.procs))
    else:
        for k, v in merge().items():
            print(k, "\n", v.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

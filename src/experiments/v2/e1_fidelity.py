"""P06.5: fidelity carry-over of the CSDE per-instance check, now with the deterministic shap_lite (M = 50).

For D2 (px4sih) and D1 (uav_attack), 10 seeds x 100 test instances (seeded draw): reference = seeded shap
PermutationExplainer (background 500, ~2048 evaluations) on the seed's FedAvg model; candidate = deterministic
shap_lite with M = 50, background 32 (first approved config of E1) and the EBAR seed rule.
Metrics per instance: Spearman rho of |phi|, top-5 and top-8 overlap, MAD of the normalised attributions (nMAD).
Output: results/v2/tables/e1_fidelity.csv (one row per dataset x seed) and results/v2/raw/e1_fidelity/*.jsonl.

    python -m experiments.v2.e1_fidelity [--seeds 0 1 ...] [--n 100]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from audit import ebar, shopping as sh
from experiments.v2.e1_shopping import approved_configs, config
from experiments.v2.models_v2 import fedavg_models, load_dataset

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "v2" / "raw" / "e1_fidelity"
TABLE = ROOT / "results" / "v2" / "tables" / "e1_fidelity.csv"
M = 50


def topk(a, b, k):
    return len(set(np.argsort(-np.abs(a))[:k]) & set(np.argsort(-np.abs(b))[:k])) / k


def nmad(a, b):
    na, nb = np.abs(a) / (np.abs(a).sum() + 1e-12), np.abs(b) / (np.abs(b).sum() + 1e-12)
    return float(np.mean(np.abs(na - nb)))


def run(dataset: str, seed: int, n: int, c: dict) -> dict:
    ds = load_dataset(dataset)
    model = fedavg_models(dataset, seed, rounds=c["model"]["rounds"], snapshots=tuple(c["model"]["alt_rounds"]) + (c["model"]["rounds"],))[c["model"]["rounds"]]
    rng = np.random.Generator(np.random.PCG64([seed, 2]))
    pool = ds["X_train"][rng.choice(len(ds["X_train"]), size=min(c["explainer"]["pool_size"], len(ds["X_train"])), replace=False)]
    ref_bg = ds["X_train"][rng.choice(len(ds["X_train"]), size=c["reference"]["background_size"], replace=False)]
    cfg, cid, bg = approved_configs(pool, [M], c["explainer"]["background_size"], 1, seed)[0]
    idx = np.sort(rng.choice(len(ds["X_test"]), size=min(n, len(ds["X_test"])), replace=False))
    d = ds["X_test"].shape[1]
    rows = []
    for i in idx:
        x = ds["X_test"][i]
        ref = sh.reference_phi(model, x, ref_bg, seed=int(rng.integers(2 ** 31)), npermutations=max(1, c["reference"]["max_evals"] // (2 * d + 1)))
        phi = sh.explain_det(model, x, bg, M, ebar.derive_seed(cid, str(ds["test_meta"].iloc[i]["flight_id"]), int(i) + 1))
        rho = spearmanr(np.abs(phi), np.abs(ref)).statistic
        rows.append({"i": int(i), "spearman": float(rho) if np.isfinite(rho) else 0.0, "top5": topk(phi, ref, 5), "top8": topk(phi, ref, 8), "nmad": nmad(phi, ref)})
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{dataset}_s{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    df = pd.DataFrame(rows)
    return {"dataset": dataset, "seed": seed, "n": len(rows), "M": M, "spearman_mean": df.spearman.mean(), "spearman_sd": df.spearman.std(),
            "top5_mean": df.top5.mean(), "top8_mean": df.top8.mean(), "nmad_mean": df.nmad.mean()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--datasets", nargs="*", default=["px4sih", "uav_attack"])
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args(argv)
    c, _ = config()
    out = []
    for dsn in a.datasets:
        for s in a.seeds:
            out.append(run(dsn, s, a.n, c))
            print(json.dumps(out[-1]), flush=True)
    new = pd.DataFrame(out)
    if TABLE.exists():
        old = pd.read_csv(TABLE)
        old = old[~old.set_index(["dataset", "seed"]).index.isin(new.set_index(["dataset", "seed"]).index)]
        new = pd.concat([old, new], ignore_index=True)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    new.sort_values(["dataset", "seed"]).to_csv(TABLE, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

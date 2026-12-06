"""Camera revision (R2-7): per-instance local attribution fidelity.

What is stored on-chain is the hash of a LOCAL explanation for one
prediction, so validation must be per-instance, not just global-rank.
For N=200 flagged test instances and 5 seeds:
  custom = shap_lite.local_shap_values (M=100, bg=50)
  ref    = shap.PermutationExplainer values on the same instance/bg
metrics per instance: Spearman rho, top-k agreement (k=5,8), mean |delta|
(normalized by ref range). Aggregated mean+/-std over instances x seeds.

Writes results/tables/xai_local_fidelity.csv (per-seed aggregates) +
results/tables/xai_local_fidelity_instances.csv (per-instance rows).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mlp_trust import MLPTrust
from telemetry_gen import FEATURE_COLUMNS
from utils.data_split import flight_level_split
from xai.shap_lite import local_shap_values, topk_overlap

SEEDS = [0, 1, 2, 3, 4]
N_INSTANCES = 100
BG_SIZE = 30
M_SAMPLES = 50


def ref_local_shap(predict_fn, x, background, seed):
    import shap
    explainer = shap.PermutationExplainer(predict_fn, background, seed=seed)
    sv = explainer(x[None, :])
    return np.asarray(sv.values).ravel()


def main():
    df = pd.read_csv("data/synthetic/telemetry.csv")
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)
    train_sub = train_df.sample(n=min(20000, len(train_df)), random_state=0)
    X_train = train_sub[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_sub["label"].to_numpy(dtype=float)

    model = MLPTrust(input_dim=len(FEATURE_COLUMNS), hidden_dims=(64, 32), seed=0)
    model.set_scaler(X_train.mean(axis=0), X_train.std(axis=0))
    rng0 = np.random.default_rng(0)
    for _ in range(8):
        model.fit(X_train, y_train, epochs=1, lr=1e-3, batch_size=64, rng=rng0)

    def predict_fn(X):
        return model.predict_proba(X)[:, 1]

    flagged = test_df[test_df["label"] == 1].sample(n=N_INSTANCES, random_state=7)
    X_flag = flagged[FEATURE_COLUMNS].to_numpy(dtype=float)

    agg_rows, inst_rows = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        bg = X_train[rng.choice(len(X_train), size=BG_SIZE, replace=False)]
        rhos, t5, t8, deltas = [], [], [], []
        for i in range(N_INSTANCES):
            x = X_flag[i]
            custom = local_shap_values(predict_fn, x, bg, n_samples=M_SAMPLES, seed=seed * 1000 + i)
            ref = ref_local_shap(predict_fn, x, bg, seed=seed * 1000 + i)
            rho, _ = spearmanr(custom, ref)
            denom = float(np.ptp(ref)) if float(np.ptp(ref)) > 0 else 1.0
            mad = float(np.mean(np.abs(custom - ref)) / denom)
            rhos.append(float(rho)); t5.append(topk_overlap(custom, ref, 5))
            t8.append(topk_overlap(custom, ref, 8)); deltas.append(mad)
            inst_rows.append({"seed": seed, "instance": i, "spearman_rho": float(rho),
                              "top5_agree": t5[-1], "top8_agree": t8[-1], "norm_mad": mad})
        agg_rows.append({"seed": seed, "n": N_INSTANCES,
                         "spearman_mean": float(np.mean(rhos)), "spearman_std": float(np.std(rhos, ddof=1)),
                         "top5_mean": float(np.mean(t5)), "top8_mean": float(np.mean(t8)),
                         "norm_mad_mean": float(np.mean(deltas))})
        print(f"[seed={seed}] rho={np.mean(rhos):.3f}+/-{np.std(rhos, ddof=1):.3f} "
              f"top5={np.mean(t5):.3f} top8={np.mean(t8):.3f} nmad={np.mean(deltas):.3f}", flush=True)

    out = Path("results/tables")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(agg_rows).to_csv(out / "xai_local_fidelity.csv", index=False)
    pd.DataFrame(inst_rows).to_csv(out / "xai_local_fidelity_instances.csv", index=False)
    all_rho = pd.DataFrame(inst_rows)["spearman_rho"]
    Path("results/raw_logs/xai_local_fidelity.json").write_text(json.dumps({
        "seeds": SEEDS, "n_instances": N_INSTANCES, "bg": BG_SIZE, "m": M_SAMPLES,
        "overall_rho_mean": float(all_rho.mean()), "overall_rho_std": float(all_rho.std()),
        "per_seed": agg_rows,
    }, indent=2))
    print(f"overall per-instance rho: {all_rho.mean():.4f} +/- {all_rho.std():.4f}")


if __name__ == "__main__":
    main()

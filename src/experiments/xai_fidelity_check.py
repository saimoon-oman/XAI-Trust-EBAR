"""Section 4 deliverables: (1) fidelity check of the custom
permutation-SHAP-style module against real SHAP (Spearman rank
correlation of global feature importances), (2) cross-client (per-depot)
consistency of global importances (top-k overlap), and (3) one LIME
local-explanation example for a single flagged flight.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mlp_trust import MLPTrust
from telemetry_gen import FEATURE_COLUMNS
from utils.data_split import flight_level_split, partition_by_depot
from xai.shap_lite import global_importance as custom_global_importance
from xai.shap_lite import pairwise_topk_consistency
from xai.real_shap_lime import fidelity_check, real_lime_local_explanation, real_shap_global_importance

SEEDS = [0, 1, 2, 3, 4]
TOP_K = 8


def main():
    df = pd.read_csv("data/synthetic/telemetry.csv")
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)

    train_sub = train_df.sample(n=min(20000, len(train_df)), random_state=0)
    X_train = train_sub[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_sub["label"].to_numpy(dtype=float)

    model = MLPTrust(input_dim=len(FEATURE_COLUMNS), hidden_dims=(64, 32), seed=0)
    model.set_scaler(X_train.mean(axis=0), X_train.std(axis=0))
    fit_rng = np.random.default_rng(0)
    for _ in range(8):
        model.fit(X_train, y_train, epochs=1, lr=1e-3, batch_size=64, rng=fit_rng)

    def predict_fn(X):
        return model.predict_proba(X)[:, 1]

    depot_partitions = partition_by_depot(train_df, FEATURE_COLUMNS)

    fidelity_rows, consistency_rows, importance_rows = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        eval_pool = X_train[rng.choice(len(X_train), size=300, replace=False)]

        print(f"[seed={seed}] custom permutation importance...")
        custom_imp = custom_global_importance(predict_fn, eval_pool, n_repeats=5, seed=seed)

        print(f"[seed={seed}] real SHAP global importance...")
        real_imp = real_shap_global_importance(predict_fn, eval_pool, background_size=30, seed=seed)

        fidelity = fidelity_check(custom_imp, real_imp)
        fidelity_rows.append({"seed": seed, **fidelity})
        importance_rows.append(pd.DataFrame({
            "feature": FEATURE_COLUMNS, "seed": seed,
            "custom_importance": custom_imp, "real_shap_importance": real_imp,
        }))

        per_depot_importance = []
        for depot_id, (X_d, y_d) in sorted(depot_partitions.items()):
            idx = rng.choice(len(X_d), size=min(150, len(X_d)), replace=False)
            per_depot_importance.append(custom_global_importance(predict_fn, X_d[idx], n_repeats=3, seed=seed))
        consistency = pairwise_topk_consistency(per_depot_importance, k=TOP_K)
        consistency_rows.append({"seed": seed, "topk_consistency": consistency})
        print(f"[seed={seed}] fidelity rho={fidelity['spearman_rho']:.3f}, "
              f"cross-client top-{TOP_K} consistency={consistency:.3f}")

    fidelity_df = pd.DataFrame(fidelity_rows)
    consistency_df = pd.DataFrame(consistency_rows)
    print(f"\nFidelity spearman_rho: {fidelity_df['spearman_rho'].mean():.4f} "
          f"+/- {fidelity_df['spearman_rho'].std():.4f} ({len(SEEDS)} seeds)")
    print(f"Cross-client top-{TOP_K} consistency: {consistency_df['topk_consistency'].mean():.4f} "
          f"+/- {consistency_df['topk_consistency'].std():.4f} ({len(SEEDS)} seeds)")

    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    fidelity_df.to_csv(out_dir / "xai_fidelity_spearman_by_seed.csv", index=False)
    consistency_df.to_csv(out_dir / "xai_cross_client_consistency_by_seed.csv", index=False)
    importance_df = pd.concat(importance_rows, ignore_index=True)
    importance_df.to_csv(out_dir / "xai_fidelity.csv", index=False)
    # Convenience single-seed-0 view sorted by real SHAP rank, for the bar-chart figure below.
    importance_seed0 = importance_df[importance_df["seed"] == 0].sort_values(
        "real_shap_importance", ascending=False)

    Path("results/raw_logs/xai_fidelity.json").write_text(json.dumps({
        "seeds": SEEDS, "top_k": TOP_K,
        "fidelity_spearman_rho_mean": float(fidelity_df["spearman_rho"].mean()),
        "fidelity_spearman_rho_std": float(fidelity_df["spearman_rho"].std()),
        "cross_client_topk_consistency_mean": float(consistency_df["topk_consistency"].mean()),
        "cross_client_topk_consistency_std": float(consistency_df["topk_consistency"].std()),
    }, indent=2))

    # One LIME local-explanation example: a single flagged (label=1) flight.
    flagged = test_df[test_df["label"] == 1]
    if len(flagged) > 0:
        instance_row = flagged.sample(n=1, random_state=0).iloc[0]
        x_instance = instance_row[FEATURE_COLUMNS].to_numpy(dtype=float)
        exp = real_lime_local_explanation(model.predict_proba, X_train, x_instance, FEATURE_COLUMNS,
                                           num_features=10, seed=0)
        try:
            import matplotlib
            matplotlib.use("Agg")
            fig = exp.as_pyplot_figure()
            fig_dir = Path("results/figures")
            fig_dir.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(fig_dir / "lime_local_explanation_example.png", dpi=150)
            print(f"Saved LIME example to {fig_dir / 'lime_local_explanation_example.png'}"
                  f" (flight_id={int(instance_row['flight_id'])}, attack_type={instance_row['attack_type']})")
        except ImportError:
            print("matplotlib not available; skipped LIME figure.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        top = importance_seed0.head(15)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(top["feature"][::-1], top["real_shap_importance"][::-1], color="#4C72B0")
        ax.set_xlabel("Mean |SHAP value| (fleet-wide)")
        ax.set_title("Global feature importance (real SHAP)")
        fig.tight_layout()
        fig_dir = Path("results/figures")
        fig.savefig(fig_dir / "shap_global_importance.png", dpi=150)
        print(f"Saved figure to {fig_dir / 'shap_global_importance.png'}")
    except ImportError:
        print("matplotlib not available; skipped SHAP bar chart.")


if __name__ == "__main__":
    main()

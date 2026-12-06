"""Section 3.2 deliverable: MLP vs. TabTransformer detection F1 under
clean (non-adversarial), centralized conditions — decides which model
becomes the paper's primary reported architecture. Per the guideline's
global multi-seed rule (Section 5.1 / working assumption 4), nothing is
reported as a finding without >=5-seed averaging.

Split is done at the flight level (not row level) to avoid leaking
correlated within-flight timesteps across train/test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mlp_trust import MLPTrust
from models.tabtransformer import TabTransformer
from telemetry_gen import FEATURE_COLUMNS
from utils.data_split import flight_level_split

SEEDS = [0, 1, 2, 3, 4]


def _metrics(y_true, probs, threshold=0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "auc": roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan"),
    }


def _train_and_eval(model_cls, model_kwargs, X_train, y_train, X_test, y_test,
                     epochs: int, lr: float, batch_size: int, seed: int) -> dict:
    model = model_cls(seed=seed, **model_kwargs)
    model.set_scaler(X_train.mean(axis=0), X_train.std(axis=0))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.fit(X_train, y_train, epochs=1, lr=lr, batch_size=batch_size, rng=rng)
    probs = model.predict_proba(X_test)[:, 1]
    return _metrics(y_test, probs)


def main():
    data_path = Path("data/synthetic/telemetry.csv")
    df = pd.read_csv(data_path)
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)

    X_train_full = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train_full = train_df["label"].to_numpy(dtype=float)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=float)

    # Subsample training rows per seed run for tractable from-scratch-NumPy
    # runtime; the flight-level test split above is untouched.
    train_subsample_n = min(20000, len(X_train_full))

    input_dim = len(FEATURE_COLUMNS)
    configs = {
        "mlp": dict(model_cls=MLPTrust, model_kwargs=dict(input_dim=input_dim, hidden_dims=(64, 32)),
                    epochs=8, lr=1e-3, batch_size=64),
        "tabtransformer": dict(model_cls=TabTransformer,
                                model_kwargs=dict(input_dim=input_dim, d_model=32, d_ff=64),
                                epochs=8, lr=1e-3, batch_size=64),
    }

    rows = []
    for model_name, cfg in configs.items():
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X_train_full), size=train_subsample_n, replace=False)
            X_train, y_train = X_train_full[idx], y_train_full[idx]
            metrics = _train_and_eval(cfg["model_cls"], cfg["model_kwargs"], X_train, y_train,
                                       X_test, y_test, cfg["epochs"], cfg["lr"], cfg["batch_size"], seed)
            metrics.update(model=model_name, seed=seed)
            rows.append(metrics)
            print(f"[{model_name} seed={seed}] f1={metrics['f1']:.4f} auc={metrics['auc']:.4f}")

    results_df = pd.DataFrame(rows)
    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "mlp_vs_tabtransformer_clean.csv", index=False)

    summary = results_df.groupby("model")[["precision", "recall", "f1", "auc"]].agg(["mean", "std"])
    summary.to_csv(out_dir / "mlp_vs_tabtransformer_clean_summary.csv")
    print("\n=== Summary (mean +/- std over {} seeds) ===".format(len(SEEDS)))
    print(summary)

    raw_log_path = Path("results/raw_logs/mlp_vs_tabtransformer_clean.json")
    raw_log_path.parent.mkdir(parents=True, exist_ok=True)
    raw_log_path.write_text(json.dumps({
        "seeds": SEEDS, "train_subsample_n": train_subsample_n,
        "n_train_flights": train_df["flight_id"].nunique(),
        "n_test_flights": test_df["flight_id"].nunique(),
        "configs": {k: {kk: vv for kk, vv in v.items() if kk not in ("model_cls",)} for k, v in configs.items()},
        "rows": rows,
    }, indent=2, default=str))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 4))
        means = summary[("f1", "mean")]
        stds = summary[("f1", "std")]
        ax.bar(means.index, means.values, yerr=stds.values, capsize=5, color=["#4C72B0", "#DD8452"])
        ax.set_ylabel("Detection F1 (clean, held-out flights)")
        ax.set_title(f"MLP vs. TabTransformer, clean conditions ({len(SEEDS)} seeds)")
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        fig_dir = Path("results/figures")
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "mlp_vs_tabtransformer_clean.png", dpi=150)
        print(f"Saved figure to {fig_dir / 'mlp_vs_tabtransformer_clean.png'}")
    except ImportError:
        print("matplotlib not available; skipped figure generation.")


if __name__ == "__main__":
    main()

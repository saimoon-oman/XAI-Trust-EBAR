"""Real-world dataset validation (user request): trains the same MLP and
TabTransformer trust classifiers used throughout this project on a real,
independently-collected public dataset, not just the synthetic telemetry
generator.

Dataset: Aissou et al., "A DATASET for GPS Spoofing Detection on Unmanned
Aerial System", Mendeley Data, DOI 10.17632/z7dj3yyzt8.3. 158,175 samples,
104 raw 8-channel GPS-receiver features (PRN, Carrier Doppler, Pseudorange,
RX time, TOW, carrier phase, correlator outputs EC/LC/PC/PIP/PQP/TCD, CN0),
label = 1 if any of the 8 channels shows a simulated spoofing attack
(simplistic/intermediate/sophisticated collapsed to a single "attack"
class, matching this project's binary trust/attack framing throughout).

Split is chronological (first 80% / last 20% of the row order in the
released file), not random, since adjacent rows are sequential receiver
samples and a random split would leak near-duplicate neighboring samples
across train/test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mlp_trust import MLPTrust
from models.tabtransformer import TabTransformer

DATA_PATH = Path("data/raw/gps_spoofing_mendeley/gps_spoofing_processed.csv")
SEEDS = [0, 1, 2, 3, 4]


def load_data():
    df = pd.read_csv(DATA_PATH)
    out_cols = [c for c in df.columns if c.startswith("Output_ch")]
    feature_cols = [c for c in df.columns if not c.startswith("Output_ch")]
    y = (df[out_cols] != 0).any(axis=1).astype(float).to_numpy()
    X = df[feature_cols].to_numpy(dtype=float)
    return X, y, feature_cols


def chronological_split(X, y, test_frac=0.2):
    n = len(y)
    n_test = int(n * test_frac)
    split = n - n_test
    return X[:split], y[:split], X[split:], y[split:]


def _metrics(y_true, probs, threshold=0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, preds),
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
    print(f"Loading {DATA_PATH} ...")
    X, y, feature_cols = load_data()
    print(f"Loaded {len(y)} rows, {len(feature_cols)} features, "
          f"label balance: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train_full, y_train_full, X_test, y_test = chronological_split(X, y, test_frac=0.2)
    print(f"Train: {len(y_train_full)} rows, Test: {len(y_test)} rows "
          f"(chronological split, no shuffling across the boundary)")

    train_subsample_n = min(6000, len(X_train_full))
    input_dim = len(feature_cols)

    configs = {
        "mlp": dict(model_cls=MLPTrust, model_kwargs=dict(input_dim=input_dim, hidden_dims=(64, 32)),
                    epochs=6, lr=1e-3, batch_size=64),
        "tabtransformer": dict(model_cls=TabTransformer,
                                model_kwargs=dict(input_dim=input_dim, d_model=32, d_ff=64),
                                epochs=6, lr=1e-3, batch_size=64),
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
    results_df.to_csv(out_dir / "real_dataset_mlp_vs_tabtransformer.csv", index=False)

    summary = results_df.groupby("model")[["accuracy", "precision", "recall", "f1", "auc"]].agg(["mean", "std"])
    summary.to_csv(out_dir / "real_dataset_mlp_vs_tabtransformer_summary.csv")
    print("\n=== Summary (mean +/- std over {} seeds) ===".format(len(SEEDS)))
    print(summary)

    Path("results/raw_logs/real_dataset_experiment.json").write_text(json.dumps({
        "dataset": "Aissou et al. GPS Spoofing Detection on UAS, Mendeley DOI 10.17632/z7dj3yyzt8.3",
        "n_rows": int(len(y)), "n_features": len(feature_cols),
        "label_balance": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "seeds": SEEDS, "train_subsample_n": train_subsample_n,
        "n_train_rows_available": int(len(y_train_full)), "n_test_rows": int(len(y_test)),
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
        ax.set_ylabel("Detection F1 (real GPS-spoofing dataset)")
        ax.set_title(f"MLP vs. TabTransformer on real data ({len(SEEDS)} seeds)")
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        fig_dir = Path("results/figures")
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "real_dataset_mlp_vs_tabtransformer.png", dpi=150)
        print(f"Saved figure to {fig_dir / 'real_dataset_mlp_vs_tabtransformer.png'}")
    except ImportError:
        print("matplotlib not available; skipped figure generation.")


if __name__ == "__main__":
    main()

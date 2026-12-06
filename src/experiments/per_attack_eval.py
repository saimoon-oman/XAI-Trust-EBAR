"""Camera revision (R2-10): per-attack-class detection + time-to-detection.

Trains the standard centralized MLP (same hyperparams as
compare_mlp_tabtransformer / xai_fidelity_check: 20k-row subsample,
8 epochs, lr=1e-3, bs=64) once per seed (5 seeds), then slices the
flight-level-split test set by attack_type and reports P/R/F1/AUC per
class. Time-to-detection = median #timesteps from first label=1 onset
to first predicted-1 at/after onset (post-onset rows only; flights
never flagged count as missed, reported as recall gap, not delay).

Writes results/tables/per_attack_class.csv + summary + raw log.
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
from telemetry_gen import FEATURE_COLUMNS
from utils.data_split import flight_level_split

SEEDS = [0, 1, 2, 3, 4]


def _metrics(y_true, probs):
    preds = (probs >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
    }
    out["auc"] = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan")
    return out, preds


def main():
    df = pd.read_csv("data/synthetic/telemetry.csv")
    train_df, test_df = flight_level_split(df, test_frac=0.2, seed=12345)
    train_sub = train_df.sample(n=min(20000, len(train_df)), random_state=0)
    X_train = train_sub[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_sub["label"].to_numpy(dtype=float)

    rows, delay_rows = [], []
    for seed in SEEDS:
        model = MLPTrust(input_dim=len(FEATURE_COLUMNS), hidden_dims=(64, 32), seed=seed)
        model.set_scaler(X_train.mean(axis=0), X_train.std(axis=0))
        rng = np.random.default_rng(seed)
        for _ in range(8):
            model.fit(X_train, y_train, epochs=1, lr=1e-3, batch_size=64, rng=rng)

        for attack in sorted(test_df["attack_type"].unique()):
            sub = test_df[test_df["attack_type"] == attack]
            if attack == "none":
                # benign flights: all rows label 0 -> report FPR-style accuracy only
                X = sub[FEATURE_COLUMNS].to_numpy(dtype=float)
                y = sub["label"].to_numpy(dtype=float)
                probs = model.predict_proba(X)[:, 1]
                m, _ = _metrics(y, probs)
                m.update(seed=seed, attack_type=attack, n_rows=len(sub),
                         n_flights=sub["flight_id"].nunique())
                rows.append(m)
                continue
            X = sub[FEATURE_COLUMNS].to_numpy(dtype=float)
            y = sub["label"].to_numpy(dtype=float)
            probs = model.predict_proba(X)[:, 1]
            m, preds = _metrics(y, probs)
            m.update(seed=seed, attack_type=attack, n_rows=len(sub),
                     n_flights=sub["flight_id"].nunique())
            rows.append(m)

            # time-to-detection per flight (post-onset rows of attacked flights)
            sub = sub.copy()
            sub["prob"] = probs
            sub["pred"] = preds
            for fid, g in sub.groupby("flight_id"):
                g = g.sort_values("timestep")
                onset_idx = g[g["label"] == 1].index
                if len(onset_idx) == 0:
                    continue
                onset_pos = g.index.get_loc(onset_idx[0])
                post = g.iloc[onset_pos:]
                hits = np.where(post["pred"].values == 1)[0]
                delay = int(hits[0]) if len(hits) else None
                delay_rows.append({"seed": seed, "attack_type": attack,
                                   "flight_id": int(fid), "delay_steps": delay,
                                   "detected": delay is not None})
        print(f"[seed={seed}] done", flush=True)

    df_rows = pd.DataFrame(rows)
    summary = df_rows.groupby("attack_type")[["accuracy", "precision", "recall", "f1", "auc"]].agg(["mean", "std"])
    ddf = pd.DataFrame(delay_rows)
    delay_summary = ddf.groupby("attack_type")["delay_steps"].agg(["median", "mean", "std", "count"])
    detect_rate = ddf.groupby("attack_type")["detected"].mean().rename("detect_rate")

    out = Path("results/tables")
    out.mkdir(parents=True, exist_ok=True)
    df_rows.to_csv(out / "per_attack_class.csv", index=False)
    summary.to_csv(out / "per_attack_class_summary.csv")
    ddf.to_csv(out / "time_to_detection.csv", index=False)
    delay_summary.join(detect_rate).to_csv(out / "time_to_detection_summary.csv")
    Path("results/raw_logs/per_attack_class.json").write_text(json.dumps({
        "seeds": SEEDS, "model": "MLPTrust(64,32), centralized, 20k subsample, 8 epochs",
        "per_class_mean": df_rows.groupby("attack_type")["f1"].mean().astype(float).to_dict(),
        "delay_median": ddf.groupby("attack_type")["delay_steps"].median().astype(float).to_dict(),
        "detect_rate": ddf.groupby("attack_type")["detected"].mean().astype(float).to_dict(),
    }, indent=2))
    print(summary.to_string())
    print(delay_summary.join(detect_rate).to_string())


if __name__ == "__main__":
    main()

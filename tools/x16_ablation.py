"""X16 (exploratory re-analysis, docs/preregistration.md "X15-X19"): ablation of EBAR's bindings.

Each attack of E1/X9/X9b/X15 frees exactly one binding and keeps the others. Nothing is recomputed: rows are read from
results/v2/tables/{e1_shopping,summary_x9,summary_x9b_e1,summary_x9b_grind,summary_x15a,summary_x15b}.csv.
Output: results/v2/tables/x16_ablation.csv (dataset, binding_removed, source, budget, ASR mean/min/max over seeds, seeds).
    python tools/x16_ablation.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

T = Path(__file__).resolve().parents[1] / "results" / "v2" / "tables"
NAMES = {"px4sih": "D2", "uav_attack": "D1", "synthetic": "D5", "uav_nidd": "D10", "rflymad": "D9"}
BIND = {"S1": "background not pinned", "S2": "seed and M not pinned", "S3": "model not registered",
        "S4": "explainer method not pinned", "G1": "seed bound to the record counter",
        "P": "input changed by one quantum (no device signature)"}


def row(ds, binding, source, budget, s: pd.Series) -> dict:
    return {"dataset": NAMES.get(ds, ds), "binding_removed": binding, "source": source, "budget": budget,
            "ASR_mean": s.mean(), "ASR_min": s.min(), "ASR_max": s.max(), "seeds": int(s.count())}


def main() -> None:
    out = []
    e1 = pd.read_csv(T / "e1_shopping.csv")
    v1 = e1[e1.version == "v1"]
    for ds, g in v1.groupby("dataset"):
        out.append(row(ds, "none (honest, first seed rule)", "E1", 1, g[g.attack == "none"].ASR))
        for a in ("S1", "S2", "S3", "S4"):
            out.append(row(ds, BIND[a], "E1", 200 if a in ("S1", "S2") else None, g[g.attack == a].ASR))
    x9b = pd.read_csv(T / "summary_x9b_e1.csv")
    for (ds, n), g in x9b.groupby(["dataset", "n_cfg"]):
        label = "none (full EBAR, 1 configuration)" if n == 1 else f"{n} configurations valid at once"
        out.append(row(ds, label, "X9b", None, g.ASR_v2rule))
    x9 = pd.read_csv(T / "summary_x9.csv")
    for a in ("S2", "G1"):
        g = x9[(x9.attack == a) & (x9.budget == 1000)]
        out.append(row("px4sih", BIND[a], "X9", 1000, g.ASR))
    gr = pd.read_csv(T / "summary_x9b_grind.csv")
    g = gr[(gr.attack == "G1") & (gr.budget == 1000)]
    out.append(row("px4sih", "none (seed per configuration, counter grinding)", "X9b", 1000, g.ASR_v2rule))
    g = gr[(gr.attack == "P") & (gr.budget == 100)]
    out.append(row("px4sih", BIND["P"], "X9b", 100, g.ASR_v2rule))
    if (T / "summary_x15a.csv").exists():
        a = pd.read_csv(T / "summary_x15a.csv")
        for ds, g in a.groupby("dataset"):
            v = g[g.version == "v1"]
            out.append(row(ds, "none (honest, first seed rule)", "X15", 1, v[v.attack == "none"].ASR))
            for k in ("S1", "S2", "S3", "S4"):
                out.append(row(ds, BIND[k], "X15", 200 if k in ("S1", "S2") else None, v[v.attack == k].ASR))
            e = g[(g.version == "ebar_v2rule") & (g.attack == "best_of_approved")]
            for n, gg in e.groupby("n_cfg"):
                label = "none (full EBAR, 1 configuration)" if int(n) == 1 else f"{int(n)} configurations valid at once"
                out.append(row(ds, label, "X15", None, gg.ASR))
    if (T / "summary_x15b.csv").exists():
        b = pd.read_csv(T / "summary_x15b.csv")
        for ds, g in b[(b.attack == "S2") & (b.budget == 1000)].groupby("dataset"):
            out.append(row(ds, BIND["S2"], "X15b", 1000, g.ASR))
    df = pd.DataFrame(out)
    df.to_csv(T / "x16_ablation.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

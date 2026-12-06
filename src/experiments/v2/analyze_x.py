"""Exploratory X1-X5 (post-CP5, descriptive only): convergence/heterogeneity, attack dose-response, Rep-Gated
sensitivity, X4 diagnostic table, per-decision cost breakdown."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from experiments.v2.analysis_common import (AGG_COLOR, AGG_LABEL, AGG_MARK, ATTACK_LABEL, DS_LABEL, NEUTRAL, ORD_COLOR,
                                            ORD_LABEL, ROOT, SLOTS, describe, fl_table, plt, save, table, write_summary)


def x1() -> list[str]:
    d = fl_table("x1_convergence")
    d["partition"] = d["partition"].fillna("non-IID").replace({"iid": "IID"})
    d.loc[d["mode"] == "central", "partition"] = "central"
    # centralised at 25 rounds (50 epochs) is the E3 run
    e3 = fl_table("e3_detection")
    c25 = e3[(e3.model == "mlp") & (e3["mode"] == "central") & e3.dataset.isin(["px4sih", "rflymad"])].assign(partition="central")
    d = pd.concat([d, c25], ignore_index=True)
    desc = describe(d, ["dataset", "partition", "rounds"])
    write_summary(desc, "x1")
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5))
    sty = {"non-IID": (SLOTS[0], "o", "-"), "IID": (SLOTS[2], "s", "-"), "central": (NEUTRAL, "D", "--")}
    for ax, ds in zip(axs, ["px4sih", "rflymad"]):
        for p, (c, mk, ls) in sty.items():
            r = desc[(desc.dataset == ds) & (desc.partition == p)].sort_values("rounds")
            ax.errorbar(r.rounds, r["mean"], yerr=[r["mean"] - r.ci_lo, r.ci_hi - r["mean"]], color=c, marker=mk, ls=ls,
                        ms=4, elinewidth=0.8, label={"central": "centralised (2 epochs per round)",
                                                     "IID": "FL, IID re-deal", "non-IID": "FL, real clients"}[p])
        ax.set_xticks([25, 50, 100])
        ax.set_xlabel("rounds")
        ax.set_title(DS_LABEL[ds], loc="left")
    axs[0].set_ylabel("F1 (mean, 95 % CI)")
    axs[1].legend(loc="lower right")
    fig.suptitle("X1 (exploratory): rounds and client heterogeneity, MLP FedAvg", x=0.01, y=1.05, ha="left", fontsize=8.5,
                 fontweight="bold")
    return save(fig, "fig_x1_convergence")


def x2() -> list[str]:
    d = pd.concat([fl_table("x2_dose"), _akrepw_x2()], ignore_index=True)
    desc = describe(d, ["dataset", "aggregator", "attack", "f"])
    write_summary(desc, "x2")
    ags = ["fedavg", "trimmed_mean", "median", "multikrum", "repgate"]
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 3.8), sharex=True)
    for i, ds in enumerate(["px4sih", "synthetic"]):
        for j, att in enumerate(["alie", "minmax", "scale"]):
            ax = axs[i, j]
            for a in ags:
                r = pd.concat([desc[(desc.dataset == ds) & (desc.aggregator == a) & (desc.attack == "none")],
                               desc[(desc.dataset == ds) & (desc.aggregator == a) & (desc.attack == att)]]).sort_values("f")
                ax.plot(r.f, r["mean"], color=AGG_COLOR[a], marker=AGG_MARK[a], ms=3.5, lw=1.2,
                        label=AGG_LABEL[a] if (i, j) == (0, 0) else None)
            r = pd.concat([desc[(desc.dataset == ds) & (desc.aggregator == "akrepw") & (desc.attack == "none")],
                           desc[(desc.dataset == ds) & (desc.aggregator == "akrepw") & (desc.attack == att)]]).sort_values("f")
            ax.plot(r.f, r["mean"], color=NEUTRAL, ls="--", marker="x", ms=3.5, lw=1.2,
                    label="AK-RepW (X6, Ajakwe & Kim reading)" if (i, j) == (0, 0) else None)
            ax.set_ylim(0, 1.02 if ds == "synthetic" else 0.52)
            if i == 0:
                ax.set_title(ATTACK_LABEL[att], loc="left")
            if j == 0:
                ax.set_ylabel(f"{DS_LABEL[ds]}\nF1 (mean)")
            if i == 1:
                ax.set_xlabel("f Byzantine of K = 15")
    fig.subplots_adjust(hspace=0.3)
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("X2 (exploratory): attack dose-response", x=0.01, y=1.0, ha="left", fontsize=8.5, fontweight="bold")
    return save(fig, "fig_x2_dose")


KEYS = ["dataset", "attack", "f", "f_hat", "seed"]


def _akrepw_all() -> pd.DataFrame:
    return fl_table("x6_akrepw")


def _akrepw_x2() -> pd.DataFrame:
    """AK-RepW runs on the X2 cells (some X2 configs coincide with E4/E5 configs; merged once by config_hash)."""
    a = _akrepw_all()
    x2 = fl_table("x2_dose")
    cells = set(zip(x2.dataset, x2.attack, x2.f))
    a = a[[(ds, at, f) in cells for ds, at, f in zip(a.dataset, a.attack, a.f)]]
    a = a[~((a.attack == "none") & a.f_hat.notna() & (a.f_hat != 0))] if "f_hat" in a else a
    return a.drop_duplicates(subset=["dataset", "attack", "f", "seed"])


def x6() -> None:
    """AK-RepW vs Rep-Gated (and every aggregator present) on the same cells, seed-paired. Exploratory."""
    from stats.tests import holm, paired_wilcoxon
    a = _akrepw_all()
    a["f_hat_eff"] = a.f_hat.fillna(a.f)
    rows, tests = [], []
    for block, src in (("E4", "e4_main"), ("E5", "e5_secondary"), ("X2", "x2_dose")):
        o = fl_table(src)
        if "dataset" not in o:
            o["dataset"] = "px4sih"
        o["f_hat_eff"] = o.f_hat.fillna(o.f) if "f_hat" in o else o.f
        cells = o[["dataset", "attack", "f", "f_hat_eff"]].drop_duplicates()
        fam = []
        for _, c in cells.iterrows():
            m = lambda df: df[(df.dataset == c.dataset) & (df.attack == c.attack) & (df.f == c.f) & (df.f_hat_eff == c.f_hat_eff)]
            ak = m(a).drop_duplicates("seed").set_index("seed").f1
            if len(ak) == 0:
                continue
            oc = m(o)
            row = {"block": block, "dataset": c.dataset, "attack": c.attack, "f": int(c.f), "akrepw": ak.mean()}
            for ag, g in oc.groupby("aggregator"):
                row[ag] = g.f1.mean()
            rows.append(row)
            if "repgate" in set(oc.aggregator):
                rg = oc[oc.aggregator == "repgate"].set_index("seed").f1
                sd = sorted(set(ak.index) & set(rg.index))
                fam.append({"block": block, "dataset": c.dataset, "attack": c.attack, "f": int(c.f), "a": "akrepw", "b": "repgate",
                            **paired_wilcoxon(ak.loc[sd].to_numpy(), rg.loc[sd].to_numpy())})
        if fam:
            adj, rej = holm([t["p"] for t in fam])
            for t, pa, rj in zip(fam, adj, rej):
                t.update(m=len(fam), p_holm=pa, significant=bool(rj))
            tests += fam
    t = pd.DataFrame(tests)
    # Post hoc (not pre-specified): with 10 seeds the smallest Wilcoxon p is 2/1024, so Holm over the 44 X2 cells can never
    # reject (44 x 0.00195 > 0.05). Holm within each dataset x attack (<= 7 cells) is added as a labelled sensitivity column.
    t["p_holm_posthoc_ds_attack"] = np.nan
    t["significant_posthoc_ds_attack"] = False
    for _, g in t.groupby(["block", "dataset", "attack"]):
        adj, rej = holm(g.p.to_numpy())
        t.loc[g.index, "p_holm_posthoc_ds_attack"] = adj
        t.loc[g.index, "significant_posthoc_ds_attack"] = rej
    t["min_possible_p_holm"] = np.minimum(1.0, t.m * 2 / 1024)
    write_summary(pd.DataFrame(rows), "x6")
    write_summary(t, "tests_x6")


def x3() -> list[str]:
    d = fl_table("x3_repgate_sens")
    d["setting"] = "default (ρ 0.8, k 3, p 3)"
    for col, name in (("rg_rho", "ρ"), ("rg_k_mad", "k_MAD"), ("rg_patience", "patience")):
        m = d[col].notna()
        d.loc[m, "setting"] = name + " = " + d.loc[m, col].map(lambda v: f"{v:g}")
    desc = describe(d, ["setting", "attack"])
    write_summary(desc, "x3")
    order = ["default (ρ 0.8, k 3, p 3)", "ρ = 0.5", "ρ = 0.95", "k_MAD = 2", "k_MAD = 4", "patience = 1", "patience = 5"]
    atts = ["none", "alie", "minmax", "scale"]
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    y = np.arange(len(order))
    for k, a in enumerate(atts):
        r = desc[desc.attack == a].set_index("setting").reindex(order)
        ax.errorbar(r["mean"], y + (k - 1.5) * 0.15, xerr=[r["mean"] - r.ci_lo, r.ci_hi - r["mean"]], fmt="os^D"[k],
                    color=SLOTS[k], ms=3.5, elinewidth=0.8, label=ATTACK_LABEL[a] + (", f = 4" if a != "none" else ""))
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 (mean, 95 % CI), D2, K = 15")
    ax.legend(loc="lower left", ncol=4, bbox_to_anchor=(0, 1.0))
    ax.set_title("X3 (exploratory): Rep-Gated parameter sensitivity", loc="left", pad=16)
    return save(fig, "fig_x3_repgate")


def x4() -> None:
    write_summary(table("e8_x4_faults"), "x4")
    # orderer memory after each X4 run (docker stats snapshot committed as mem_after.txt)
    rows = []
    unit = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}
    for run in sorted((ROOT / "results/v2/ledger/e8/bft_x4_n4diag").glob("N*_rep*"),
                      key=lambda p: (int(p.name.split("_rep")[1]), p.name.split("_rep")[0])):   # run order: N3, N4 per rep
        for line in (run / "mem_after.txt").read_text().splitlines():
            name, use = line.split()[0], line.split()[1]
            if name.startswith("orderer"):
                val = float(re.sub(r"[A-Za-z]", "", use)) * unit[re.sub(r"[0-9.]", "", use)]
                rows.append({"run": run.name, "order": len({r["run"] for r in rows} | {run.name}), "container": name.split(".")[0], "mem_mib": val})
    write_summary(pd.DataFrame(rows), "x4_mem")


def x5() -> list[str]:
    rows = []
    for o in ("raft4", "bft"):
        s = json.loads((ROOT / f"results/v2/ledger/x5/{o}/summary.json").read_text())
        for grp, keys in (("edge", ["score_ms", "explain_ms", "hash_cas_ms"]), ("ledger", ["submit_ms", "commit_ms"]),
                          ("auditor", ["rap_ms"])):
            for k in keys:
                rows.append({"orderer": o, "group": grp, "stage": k, **s[grp][k]})
        rows.append({"orderer": o, "group": "total", "stage": "edge_plus_ledger_ms", **s["edge_plus_ledger_ms"]})
    t = pd.DataFrame(rows)
    write_summary(t, "x5")
    stages = [("score_ms", "score"), ("explain_ms", "explain"), ("hash_cas_ms", "hash + CAS"), ("submit_ms", "endorse + submit"),
              ("commit_ms", "order + commit")]
    fig, ax = plt.subplots(figsize=(6.3, 1.8))
    cols = [SLOTS[0], SLOTS[2], SLOTS[6], SLOTS[3], SLOTS[1]]
    for i, o in enumerate(("raft4", "bft")):
        left = 0.0
        for (k, lab), c in zip(stages, cols):
            v = t[(t.orderer == o) & (t.stage == k)]["p50"].iloc[0]
            ax.barh(i, v, left=left, color=c, height=0.5, edgecolor="white", linewidth=1, label=lab if i == 0 else None)
            left += v
        ax.text(left, i, f"  {left:,.0f} ms", va="center", fontsize=7)
    ax.set_yticks([0, 1], [ORD_LABEL["raft4"], ORD_LABEL["bft"]])
    ax.set_xlim(0, 2600)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("cumulative median time per audited decision (ms); per-UAV decision interval is 20,000 ms")
    ax.legend(loc="lower left", ncol=5, bbox_to_anchor=(0, 1.0))
    ax.set_title("X5 (exploratory): cost of one audited decision, one decision in flight", loc="left", pad=16)
    return save(fig, "fig_x5_cost")


def main() -> dict:
    figs = x1() + x2() + x3() + x5()
    x4()
    x6()
    return {"figures": figs}


if __name__ == "__main__":
    print(main())

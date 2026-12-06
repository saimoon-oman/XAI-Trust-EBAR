"""E3 (RQ4): H1 FL vs centralised (paired TOST, delta 0.02) per dataset x model; detection and TTD figures."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.v2.analysis_common import DS_LABEL, NEUTRAL, SLOTS, describe, fl_table, paired, plt, save, write_summary
from stats.tost import tost_paired

WITHIN = ["synthetic", "uav_nidd", "rflymad", "alfa", "mendeley", "px4sih", "uav_sead"]
VARIANTS = [("mlp", "fl"), ("mlp", "central"), ("tabtransformer", "fl"), ("tabtransformer", "central"), ("gbt", "central")]
V_LABEL = {("mlp", "fl"): "MLP, FL", ("mlp", "central"): "MLP, central", ("tabtransformer", "fl"): "TabTransformer, FL",
           ("tabtransformer", "central"): "TabTransformer, central", ("gbt", "central"): "GBT, central (reference)"}
V_STYLE = {("mlp", "fl"): (SLOTS[0], "o"), ("mlp", "central"): (SLOTS[0], "o"), ("tabtransformer", "fl"): (SLOTS[1], "s"),
           ("tabtransformer", "central"): (SLOTS[1], "s"), ("gbt", "central"): (NEUTRAL, "D")}


def main() -> dict:
    d = fl_table("e3_detection")
    cols = ["f1", "auroc", "accuracy", "ttd_median_s", "ttd_p90_s", "false_alarms_per_flight_hour"]
    desc = describe(d, ["dataset", "model", "mode"])
    for c in cols[1:]:
        desc = desc.merge(describe(d, ["dataset", "model", "mode"], c)[["dataset", "model", "mode", "mean"]]
                          .rename(columns={"mean": f"{c}_mean"}), on=["dataset", "model", "mode"], how="left")
    det = d.groupby(["dataset", "model", "mode"]).apply(lambda g: g.ttd_detected.sum() / g.ttd_attacked_flights.sum()
                                                         if g.ttd_attacked_flights.sum() else np.nan, include_groups=False)
    desc = desc.merge(det.rename("ttd_detected_frac").reset_index(), on=["dataset", "model", "mode"], how="left")
    write_summary(desc, "e3")
    h1 = []
    for ds in WITHIN:
        for m in ("mlp", "tabtransformer"):
            x, y = paired(d[(d.dataset == ds) & (d.model == m)], {"mode": "fl"}, {"mode": "central"})
            h1.append({"experiment": "e3", "family": "H1", "dataset": ds, "model": m, "a": "fl", "b": "central",
                       **tost_paired(x, y, 0.02)})
    h1 = pd.DataFrame(h1)
    write_summary(h1, "tost_e3")
    figs = []
    # detection by dataset: dot + 95 % CI per variant
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    off = np.linspace(-0.3, 0.3, len(VARIANTS))
    for k, v in enumerate(VARIANTS):
        c, mk = V_STYLE[v]
        r = desc[(desc.model == v[0]) & (desc["mode"] == v[1])].set_index("dataset").reindex(WITHIN)
        x = np.arange(len(WITHIN)) + off[k]
        ax.errorbar(x, r["mean"], yerr=[r["mean"] - r.ci_lo, r.ci_hi - r["mean"]], fmt=mk, color=c, ms=4,
                    mfc=c if v[1] == "fl" else "white", mew=1.0, elinewidth=0.8, capsize=0, label=V_LABEL[v])
    ax.set_xticks(range(len(WITHIN)), [DS_LABEL[s] for s in WITHIN], rotation=20, ha="right")
    ax.set_ylabel("window-level F1 (mean, 95 % CI)")
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("E3: detection by dataset (filled = federated, open = centralised)", loc="left")
    figs += save(fig, "fig_e3_detection")
    # time to detect: median and P90 per dataset (MLP FL); per-flight TTD was not stored, so no CDF
    t = desc[(desc.model == "mlp") & (desc["mode"] == "fl") & desc.ttd_median_s_mean.notna()].set_index("dataset")
    order = [s for s in WITHIN if s in t.index]
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    y = np.arange(len(order))
    ax.hlines(y, t.loc[order, "ttd_median_s_mean"], t.loc[order, "ttd_p90_s_mean"], color=NEUTRAL, lw=1.5)
    ax.plot(t.loc[order, "ttd_median_s_mean"], y, "o", color=SLOTS[0], label="median TTD")
    ax.plot(t.loc[order, "ttd_p90_s_mean"], y, "s", color=SLOTS[0], mfc="white", label="P90 TTD")
    for yi, s in zip(y, order):
        ax.text(t.loc[s, "ttd_p90_s_mean"], yi, f"  {100 * t.loc[s, 'ttd_detected_frac']:.0f} % of attacked flights detected",
                va="center", fontsize=6.5, color="#666666")
    ax.set_yticks(y, [DS_LABEL[s] for s in order])
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 2000)
    ax.set_xlabel("time to detect after onset (s, mean over 10 seeds; symlog)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.25))
    ax.set_title("E3: time to detect, MLP federated", loc="left")
    figs += save(fig, "fig_e3_ttd")
    return {"figures": figs, "h1_equivalent": int(h1.equivalent.sum()), "h1_n": len(h1)}


if __name__ == "__main__":
    print(main())

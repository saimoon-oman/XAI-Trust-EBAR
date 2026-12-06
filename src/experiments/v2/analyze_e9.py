"""E9 (RQ6): H6 F1 at eps = 8 equivalent to eps = inf (paired TOST) per aggregator x {clean, ALIE};
privacy-utility curves; randomized top-m Krum selection entropy vs F1 and identity leak."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments.v2.analysis_common import (AGG_COLOR, AGG_LABEL, AGG_MARK, ROOT, describe, fl_table, paired, plt,
                                            save, write_summary)
from stats.tost import tost_paired

AG = ["fedavg", "trimmed_mean", "krum"]


def main() -> dict:
    d = fl_table("e9_privacy")
    d["eps"] = d.dp_eps.fillna(np.inf)
    dp = d[d.rkrum_m.isna()]
    rk = d[d.rkrum_m.notna()]
    desc = describe(dp, ["aggregator", "attack", "eps"])
    write_summary(desc, "e9")
    h6 = []
    for a in AG:
        for att in ("none", "alie"):
            g = dp[(dp.aggregator == a) & (dp.attack == att)]
            x, y = paired(g, {"eps": 8.0}, {"eps": np.inf})
            h6.append({"experiment": "e9", "family": "H6", "aggregator": a, "attack": att, "a": "eps8", "b": "eps_inf",
                       **tost_paired(x, y, 0.02)})
    h6 = pd.DataFrame(h6)
    write_summary(h6, "tost_e9")
    # randomized Krum: F1 and identity leak per m (cos-match rate from the raw traces)
    leak = []
    for l in (ROOT / "results/v2/raw/e9_privacy.jsonl").read_text().splitlines():
        r = json.loads(l)
        m = r["config"].get("rkrum_m")
        if m:
            cm = r["trace"]["rk_cos_match"]
            leak.append({"m": m, "attack": r["config"]["attack"], "seed": r["seed"], "f1": r["metrics"]["f1"],
                         "cos_match_rate": float(np.mean(cm)), "entropy_bits": float(np.log2(m))})
    leak = pd.DataFrame(leak)
    lk = leak.groupby(["m", "attack"]).agg(f1=("f1", "mean"), f1_sd=("f1", "std"), cos_match=("cos_match_rate", "mean"),
                                           entropy_bits=("entropy_bits", "first")).reset_index()
    write_summary(lk, "e9_rkrum")
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    xs = [1, 2, 4, 8, 16]   # plotting positions; inf drawn at 16
    lab = {1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8", np.inf: "∞ (no DP)"}
    for ax, att in zip(axs, ("none", "alie")):
        for a in AG:
            r = desc[(desc.aggregator == a) & (desc.attack == att)].sort_values("eps")
            ax.errorbar(xs, r["mean"], yerr=[r["mean"] - r.ci_lo, r.ci_hi - r["mean"]], color=AGG_COLOR[a],
                        marker=AGG_MARK[a], ms=4, lw=1.5, elinewidth=0.8, label=AGG_LABEL[a])
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [lab[e] for e in sorted(desc.eps.unique())])
        ax.minorticks_off()
        ax.set_xlabel("privacy budget ε (δ = 1/150, 25 rounds)")
        ax.set_title("clean" if att == "none" else "ALIE, f = 3", loc="left")
    axs[0].set_ylabel("F1 (mean, 95 % CI)")
    axs[0].legend(loc="lower right")
    fig.suptitle("E9: client-level DP for the released global model (D2, K = 15)", x=0.01, y=1.05, ha="left", fontsize=8.5,
                 fontweight="bold")
    figs = save(fig, "fig_e9_privacy")
    return {"figures": figs, "h6_equivalent": int(h6.equivalent.sum()), "h6_n": len(h6)}


if __name__ == "__main__":
    print(main())

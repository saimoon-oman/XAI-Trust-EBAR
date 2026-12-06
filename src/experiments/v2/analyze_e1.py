"""E1 (RQ1): explanation-shopping success (rate at which the true top feature is hidden) by version x attack."""
from __future__ import annotations

import numpy as np

from experiments.v2.analysis_common import DS_LABEL, NEUTRAL, SLOTS, describe, plt, save, table, write_summary

ATT = ["none", "S1", "S2", "S3", "S4"]
ATT_LABEL = {"none": "honest", "S1": "S1 background", "S2": "S2 seed / M", "S3": "S3 model swap", "S4": "S4 explainer swap"}
DS = ["px4sih", "uav_attack", "synthetic"]


def main() -> dict:
    d = table("e1_shopping")
    d["variant"] = np.where(d.version == "v2", "EBAR, " + d.n_cfg.fillna(0).astype(int).astype(str) + " cfg", d.version)
    desc = describe(d, ["dataset", "variant", "attack"], "ASR")
    write_summary(desc, "e1")
    variants = ["v1", "EBAR, 1 cfg", "EBAR, 2 cfg", "EBAR, 4 cfg"]
    colors = {"v1": NEUTRAL, "EBAR, 1 cfg": SLOTS[0], "EBAR, 2 cfg": SLOTS[2], "EBAR, 4 cfg": SLOTS[6]}
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.5), sharey=True)
    w = 0.2
    for ax, ds in zip(axs, DS):
        for k, v in enumerate(variants):
            r = desc[(desc.dataset == ds) & (desc.variant == v)].set_index("attack").reindex(ATT)
            x = np.arange(len(ATT)) + (k - 1.5) * w
            ax.bar(x, r["mean"], width=w - 0.03, color=colors[v], label=v if ds == DS[0] else None)
        ax.set_xticks(range(len(ATT)), ["H", "S1", "S2", "S3", "S4"])
        ax.set_title(DS_LABEL[ds], loc="left")
        ax.set_ylim(0, 1.0)
    axs[0].set_ylabel("top feature hidden (rate)")
    fig.legend(loc="upper right", ncol=4, bbox_to_anchor=(1.0, 1.06))
    fig.suptitle("E1: explanation shopping (H = honest)", x=0.01, y=1.04, ha="left", fontsize=8.5, fontweight="bold")
    note = "v0 and v1.5 are identical to v1 in every cell."
    fig.text(0.01, -0.04, note, fontsize=6.5, color="#666666")
    return {"figures": save(fig, "fig_e1_shopping")}


if __name__ == "__main__":
    print(main())

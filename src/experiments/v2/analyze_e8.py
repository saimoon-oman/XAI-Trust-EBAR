"""E8 (RQ3): fault injection; success rate per 5 s bin around the fault, Raft-4 vs SmartBFT-4 (valid runs only)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.v2.analysis_common import ORD_COLOR, ORD_LABEL, plt, save, table, write_summary

SC = [("N1", "N1", "100 ms ± 20 ms delay"), ("N2b", "N2b", "5 % packet loss"), ("N3", "N3", "one peer cut off"),
      ("N4f", "N4", "one orderer cut off\n(Raft: a follower)"), ("N4l", None, "Raft leader cut off\n(Raft only)"),
      (None, "N5", "2 of 4 orderers cut off\n(SmartBFT only)")]


def main() -> dict:
    f = table("e8_faults")
    v = f[f.valid & (f.status == "ok")]
    cols = ["baseline_success", "fault_success", "recovery_success", "baseline_p95", "fault_p95", "ttr_s"]
    v = v.assign(ttr_s=v.ttr_s.fillna(np.inf))   # NaN = p95 not back within 20 % of baseline in 120 s: censored, not missing
    s = v.groupby(["orderer", "scenario"])[cols].median().reset_index()
    s["ttr_s"] = s.ttr_s.replace(np.inf, np.nan)   # median itself censored -> reported as "not within 120 s"
    s = s.merge(v.groupby(["orderer", "scenario"]).ttr_s.apply(lambda x: int(np.isfinite(x).sum())).rename("recovered_reps")
                .reset_index(), on=["orderer", "scenario"])
    s = s.merge(v.groupby(["orderer", "scenario"]).size().rename("valid_reps").reset_index(), on=["orderer", "scenario"])
    write_summary(s, "e8")
    bins = table("e8_bins")
    valid = set(zip(v.orderer, v.scenario, v.rep.astype(int)))
    bins = bins[[(o, sc, int(r)) in valid for o, sc, r in zip(bins.orderer, bins.scenario, bins.rep)]]
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 3.6), sharex=True, sharey=True)
    for ax, (rs, bs, title) in zip(axs.flat, SC):
        for o, sc in (("raft4", rs), ("bft", bs)):
            if sc is None:
                continue
            g = bins[(bins.orderer == o) & (bins.scenario == sc)].groupby("bin_start_s_from_heal").success
            m = g.median()
            ax.plot(m.index, m.values, color=ORD_COLOR[o], lw=1.2, label=ORD_LABEL[o] if ax is axs.flat[0] else None)
            ax.fill_between(m.index, g.min(), g.max(), color=ORD_COLOR[o], alpha=0.15, lw=0)
        ax.axvspan(-60, 0, color="#e6e6e6", lw=0, zorder=0)
        ax.set_title(title, loc="left", fontsize=7)
        ax.set_ylim(-0.03, 1.05)
    for ax in axs[1]:
        ax.set_xlabel("s from heal (grey = fault)")
    for ax in axs[:, 0]:
        ax.set_ylabel("commit success")
    fig.subplots_adjust(hspace=0.6)
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("E8: recovery timelines at 50 TPS (median of valid reps, band = min-max)", x=0.01, y=1.01, ha="left",
                 fontsize=8.5, fontweight="bold")
    return {"figures": save(fig, "fig_e8_recovery")}


if __name__ == "__main__":
    print(main())

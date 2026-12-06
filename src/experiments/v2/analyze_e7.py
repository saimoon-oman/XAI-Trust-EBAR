"""E7 (RQ3): rate-latency (p50 line, p95-p99 band) Raft-4 vs SmartBFT-4; storage growth per record."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.v2.analysis_common import ORD_COLOR, ORD_LABEL, plt, save, table, write_summary

POL = {"default": "OutOf(2) endorsement", "and3": "AND(all 3) endorsement"}


def main() -> dict:
    d = table("e7_ledger")
    d["degraded"] = d.degraded.notna()
    ok = d[~d.degraded]
    agg = ok.groupby(["orderer", "policy", "mode", "offered"]).agg(
        reps=("rep", "size"), achieved_tps=("achieved_tps", "median"), records_per_s=("records_per_s", "median"),
        p50=("p50", "median"), p95=("p95", "median"), p99=("p99", "median"), fail_rate=("fail_rate", "median"),
        cpu_peak=("cpu_peak", "max"), mem_peak=("mem_peak", "max"), bytes_per_record=("bytes_per_record", "median")).reset_index()
    agg = agg.merge(d.groupby(["orderer", "policy", "mode", "offered"]).degraded.sum().rename("degraded_reps").reset_index(),
                    on=["orderer", "policy", "mode", "offered"])
    write_summary(agg, "e7")
    figs = []
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    for ax, pol in zip(axs, ["default", "and3"]):
        for o in ["raft4", "bft"]:
            r = agg[(agg.orderer == o) & (agg.policy == pol) & (agg["mode"] == "record")].sort_values("offered")
            c = ORD_COLOR[o]
            ax.fill_between(r.offered, r.p95 / 1000, r.p99 / 1000, color=c, alpha=0.18, lw=0)
            ax.plot(r.offered, r.p95 / 1000, color=c, lw=0.8, ls="--")
            ax.plot(r.offered, r.p50 / 1000, color=c, marker="o" if o == "raft4" else "s", label=f"{ORD_LABEL[o]} p50")
        ax.set_yscale("log")
        ax.set_xlabel("offered load (decisions/s)")
        ax.set_title(POL[pol], loc="left")
    axs[0].set_ylabel("commit latency (s, log)")
    axs[0].legend(loc="upper left", title="dashed = p95, band = p95-p99", title_fontsize=6.5)
    fig.suptitle("E7: rate vs latency, one record per transaction (single-host emulation, 1 CPU per container)", x=0.01, y=1.06, ha="left",
                 fontsize=8.5, fontweight="bold")
    figs += save(fig, "fig_e7_latency")
    # storage growth: measured bytes per record (per-record vs batched), raft4 default at 50 TPS
    b = ok[(ok.orderer == "raft4") & (ok.policy == "default") & (ok.offered == 50)].groupby("mode").bytes_per_record.median()
    n = np.array([0, 1e5, 1e6])
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    for mode, c, mk, lab in (("record", ORD_COLOR["raft4"], "o", "one record per transaction"),
                             ("batch", "#00b894", "s", "32 records per transaction")):
        ax.plot(n / 1e6, n * b[mode] / 2**30, color=c, marker=mk, label=f"{lab} ({b[mode] / 1024:.2f} KiB/record)")
    ax.set_xlabel("audited decisions (millions)")
    ax.set_ylabel("ledger growth per peer (GiB)")
    ax.legend(loc="upper left")
    ax.set_title("E7: storage growth", loc="left")
    figs += save(fig, "fig_e7_storage")
    return {"figures": figs}


if __name__ == "__main__":
    print(main())

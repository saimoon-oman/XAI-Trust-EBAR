"""E4 + E4-supp (RQ5): H2 (robust vs FedAvg), H3 (Rep-Gated vs other robust), H4 (Rep-Gated ~ Trimmed-mean clean),
H5 (Rep-Gated static vs rotating). Robustness heatmap with hatched invalid cells."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from experiments.v2.analysis_common import (AGG_LABEL, AGGS, ATTACK_LABEL, ROBUST, SEQ, describe, fl_table, paired,
                                            plt, save, write_summary)
from stats.tests import holm, paired_wilcoxon
from stats.tost import tost_paired

ATTACKS = ["label_flip", "scale", "alie", "ipm_0.1", "minmax", "minsum"]


def h2_h3(d: pd.DataFrame, experiment: str, by_dataset: bool = False) -> pd.DataFrame:
    rows = []
    keys = ["dataset", "attack", "f"] if by_dataset else ["attack", "f"]
    att = d[d.attack != "none"]
    for key, g in att.groupby(keys):
        key = dict(zip(keys, key))
        present = [a for a in AGGS if a in set(g.aggregator)]
        for fam, pairs in (("H2", [(a, "fedavg") for a in present if a != "fedavg"]),
                           ("H3", [("repgate", a) for a in present if a not in ("fedavg", "repgate")])):
            res = []
            for a, b in pairs:
                x, y = paired(g, {"aggregator": a}, {"aggregator": b})
                res.append({"experiment": experiment, "family": fam, **key, "a": a, "b": b, **paired_wilcoxon(x, y)})
            if res:
                adj, rej = holm([r["p"] for r in res])
                for r, pa, rj in zip(res, adj, rej):
                    r.update(m=len(res), p_holm=pa, significant=bool(rj))
                rows += res
    return pd.DataFrame(rows)


def degradation(d: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """dF1 = F1(clean, same aggregator, same seed) - F1(attacked)."""
    c = clean.set_index(["aggregator", "seed"]).f1
    out = d[d.attack != "none"].copy()
    out["dF1"] = [c.get((a, s), np.nan) - f for a, s, f in zip(out.aggregator, out.seed, out.f1)]
    return out


def heatmap(desc: pd.DataFrame, valid: set, fname: str, title: str, attacks=ATTACKS, fs=(3, 4)) -> list[str]:
    cols = [(a, f) for a in attacks for f in fs]
    M = np.full((len(AGGS), len(cols)), np.nan)
    for i, ag in enumerate(AGGS):
        for j, (a, f) in enumerate(cols):
            r = desc[(desc.aggregator == ag) & (desc.attack == a) & (desc.f == f)]
            if len(r):
                M[i, j] = r["mean"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ax.grid(False)
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=0.5, aspect="auto")
    for i, ag in enumerate(AGGS):
        for j, (a, f) in enumerate(cols):
            if (ag, f) not in valid:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="////", edgecolor="#9c9c9c", lw=0))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6, color="#666666")
            elif np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > 0.33 else "#191919")
    ax.set_yticks(range(len(AGGS)), [AGG_LABEL[a] for a in AGGS])
    ax.set_xticks(range(len(cols)), [f"f={f}" for _, f in cols])
    for k, a in enumerate(attacks):
        ax.text(k * len(fs) + (len(fs) - 1) / 2, -1.0, ATTACK_LABEL[a], ha="center", va="bottom", fontsize=7, fontweight="bold")
        if k:
            ax.axvline(k * len(fs) - .5, color="white", lw=2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("mean F1 (10 seeds)", fontsize=7)
    cb.outline.set_visible(False)
    ax.set_title(title, pad=24, loc="left")
    return save(fig, fname)


def main() -> dict:
    d = fl_table("e4_main")
    clean = d[d.attack == "none"]
    desc = describe(d, ["aggregator", "attack", "f"])
    deg = degradation(d, clean)
    desc = desc.merge(describe(deg, ["aggregator", "attack", "f"], "dF1")[["aggregator", "attack", "f", "mean", "sd"]]
                      .rename(columns={"mean": "dF1_mean", "sd": "dF1_sd"}), how="left", on=["aggregator", "attack", "f"])
    desc = desc.merge(describe(d, ["aggregator", "attack", "f"], "auroc")[["aggregator", "attack", "f", "mean"]]
                      .rename(columns={"mean": "auroc_mean"}), on=["aggregator", "attack", "f"])
    write_summary(desc, "e4")
    tests = h2_h3(d, "e4")
    # H4: Rep-Gated equivalent to Trimmed-mean without attack
    x, y = paired(clean, {"aggregator": "repgate"}, {"aggregator": "trimmed_mean"})
    h4 = pd.DataFrame([{"experiment": "e4", "family": "H4", "attack": "none", "f": 0, "a": "repgate", "b": "trimmed_mean",
                        **tost_paired(x, y, 0.02)}])
    # H5: Rep-Gated static (E4 main, f = 3) vs rotating (E4-supp, f = 3); Holm over the 3 attacks
    s = fl_table("e4_supp")
    h5 = []
    for a in ["label_flip", "alie", "minmax"]:
        st = d[(d.aggregator == "repgate") & (d.attack == a) & (d.f == 3)].set_index("seed").f1
        ro = s[(s.aggregator == "repgate") & (s.attack == a) & (s.set == "rotating")].set_index("seed").f1
        sd = sorted(set(st.index) & set(ro.index))
        h5.append({"experiment": "e4_supp", "family": "H5", "attack": a, "f": 3, "a": "repgate_static",
                   "b": "repgate_rotating", **paired_wilcoxon(st.loc[sd].to_numpy(), ro.loc[sd].to_numpy())})
    adj, rej = holm([r["p"] for r in h5])
    for r, pa, rj in zip(h5, adj, rej):
        r.update(m=3, p_holm=pa, significant=bool(rj))
    write_summary(pd.concat([tests, pd.DataFrame(h5)], ignore_index=True), "tests_e4")
    write_summary(h4, "tost_e4")
    write_summary(describe(s, ["aggregator", "attack", "set"]), "e4_supp")
    valid = {(a, f) for a in AGGS for f in (3, 4) if not (a == "bulyan" and f == 4)}
    figs = heatmap(desc, valid, "fig_e4_robustness", "E4 (D2): mean F1 under attack, K = 15")
    return {"figures": figs, "n_tests": len(tests) + len(h5)}


if __name__ == "__main__":
    print(main())

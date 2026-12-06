"""E6 (RQ5): Krum / Multi-Krum / Bulyan validity map over (K, f); cells outside the regime hatched."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Rectangle

from experiments.v2.analysis_common import AGG_LABEL, ATTACK_LABEL, SEQ, describe, fl_table, plt, save, write_summary

AG = ["krum", "multikrum", "bulyan"]
KS = [5, 8, 10, 15]
FS = list(range(0, 8))


def main() -> dict:
    d = fl_table("e6_validity")
    desc = describe(d, ["aggregator", "attack", "K", "f", "valid_regime"])
    write_summary(desc, "e6")
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.4), sharex=True, sharey=True)
    for i, att in enumerate(["alie", "minmax"]):
        for j, ag in enumerate(AG):
            ax = axs[i, j]
            ax.grid(False)
            M = np.full((len(KS), len(FS)), np.nan)
            V = np.zeros_like(M, dtype=bool)
            for a, K in enumerate(KS):
                for b, f in enumerate(FS):
                    r = desc[(desc.aggregator == ag) & (desc.K == K) & (desc.f == f) &
                             ((desc.attack == att) if f else (desc.attack == "none"))]
                    if len(r):
                        M[a, b] = r["mean"].iloc[0]
                        V[a, b] = bool(r.valid_regime.iloc[0])
            im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=0.5, origin="lower", aspect="auto")
            for a in range(len(KS)):
                for b in range(len(FS)):
                    if np.isnan(M[a, b]):
                        continue
                    if not V[a, b]:
                        ax.add_patch(Rectangle((b - .5, a - .5), 1, 1, fill=False, hatch="////", edgecolor="#9c9c9c", lw=0))
                    ax.text(b, a, f"{M[a, b]:.2f}".lstrip("0"), ha="center", va="center", fontsize=5,
                            color="white" if M[a, b] > 0.33 else "#191919")
            ax.set_xticks(range(len(FS)), FS)
            ax.set_yticks(range(len(KS)), KS)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(AGG_LABEL[ag], loc="left")
            if j == 0:
                ax.set_ylabel(f"{ATTACK_LABEL[att]}\nK clients")
            if i == 1:
                ax.set_xlabel("f Byzantine")
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01)
    cb.set_label("mean F1; hatched = outside validity regime; blank = cannot run", fontsize=6.5)
    cb.outline.set_visible(False)
    fig.suptitle("E6: validity map (D2, mean F1; values shown as .xx), f = 0 column is clean", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    return {"figures": save(fig, "fig_e6_validity")}


if __name__ == "__main__":
    print(main())

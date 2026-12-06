"""Section 3 / 8.3 figure: static architecture diagram for the LaTeX paper
(a simplified, single-column-width rendering of the content in
paper/diagrams/proposed-architecture.html, which is the full interactive
version)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FLAG = "#C1502E"
ACCENT = "#1B7A72"
NEUTRAL = "#16212B"


def box(ax, xy, w, h, text, color=NEUTRAL, fill=None, fontsize=8.5):
    x, y = xy
    fb = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                         linewidth=1.3, edgecolor=color, facecolor=fill or "white", zorder=2)
    ax.add_patch(fb)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
             color=NEUTRAL, zorder=3, wrap=True)
    return (x + w / 2, y), (x + w / 2, y + h)


def arrow(ax, p1, p2, color=NEUTRAL, label=None, fontsize=7):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=10, linewidth=1.2,
                         color=color, zorder=1)
    ax.add_patch(a)
    if label:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx + 0.15, my, label, fontsize=fontsize, color=color, va="center")


def main():
    fig, ax = plt.subplots(figsize=(3.4, 7.2))
    ax.set_xlim(0, 3)
    ax.set_ylim(7.4, 15.6)
    ax.axis("off")

    y = 14.6
    (bx1, top1) = box(ax, (0.15, y), 2.7, 0.8, "Depot fleets\n(non-IID UAV telemetry)")
    y -= 1.15
    (bx2, top2) = box(ax, (0.15, y), 2.7, 0.7, "FL clients\n(local MLP / TabTransformer)")
    arrow(ax, bx1, top2)
    y -= 1.05
    (bx3, top3) = box(ax, (0.15, y), 2.7, 0.85,
                       "Byzantine-robust aggregator\n(FedAvg / Krum / Trimmed-mean)",
                       color=FLAG, fill="#FBEBE5")
    arrow(ax, bx2, top3)
    y -= 1.2
    (bx4a, top4a) = box(ax, (0.15, y), 1.25, 0.85, "Global\ntrust model", fontsize=8)
    (bx4b, top4b) = box(ax, (1.6, y), 1.25, 0.85, "XAI module\n(SHAP/LIME)",
                         color=FLAG, fill="#FBEBE5", fontsize=8)
    arrow(ax, bx3, ((bx4a[0] + bx4b[0]) / 2, y + 0.85))
    y -= 1.0
    (bx5, top5) = box(ax, (0.15, y), 2.7, 0.75,
                       "Smart contract\natomic commit: score + explanation hash",
                       color=FLAG, fill="#FBEBE5", fontsize=8)
    arrow(ax, bx4a, (bx5[0] - 0.5, y + 0.75), label="score s")
    arrow(ax, bx4b, (bx5[0] + 0.5, y + 0.75), label="hash h", color=FLAG)
    y -= 1.1
    (bx6, top6) = box(ax, (0.15, y), 2.7, 0.8, "Hyperledger Fabric ledger\n(peers + consensus)",
                       color=ACCENT, fill="#E4F1EF")
    arrow(ax, bx5, top6)
    y -= 1.05
    (bx7, top7) = box(ax, (0.15, y), 2.7, 0.7, "Audit / query layer\n(dashboard, GetTrustHistory)")
    arrow(ax, bx6, top7)

    fig.tight_layout()
    out_dir = Path("paper/overleaf_package/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "architecture.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "architecture.png", dpi=200, bbox_inches="tight")
    print(f"Saved {out_dir / 'architecture.pdf'} and .png")


if __name__ == "__main__":
    main()

"""Graphical abstract for the BCRA submission (Elsevier: >= 1328 x 531 px, readable at 13 x 5 cm).

    python tools/graphical_abstract.py [numbers.tex] [out_dir]

Every number is read from paper/journal/generated/numbers.tex (generated from results/v2), never typed by hand.
Writes graphical_abstract.pdf and graphical_abstract.png (300 dpi).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def macros(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}%", line)
        if m:
            out[m.group(1)] = m.group(2).replace("{,}", ",")
    return out


def box(ax, x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=10.5, weight="bold", color="#1f2937")
    ax.text(x + w / 2, y + h - 0.105, body, ha="center", va="top", fontsize=8.3, color="#374151", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, label=None, dy=0.03):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.4, color="#4b5563"))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="bottom", fontsize=7.8, color="#4b5563")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    num = Path(argv[0]) if argv else ROOT / "paper/journal/generated/numbers.tex"
    out = Path(argv[1]) if len(argv) > 1 else ROOT / "paper/bcra"
    N = macros(num)
    fig = plt.figure(figsize=(13.28, 5.31), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.955, "Evidence-bound, replay-verifiable audit records for federated UAV risk scoring",
            ha="center", va="top", fontsize=14, weight="bold", color="#111827")
    blue, green, amber = ("#eff6ff", "#3b82f6"), ("#ecfdf5", "#10b981"), ("#fffbeb", "#f59e0b")
    box(ax, 0.02, 0.52, 0.2, 0.32, "Operator (Org1)",
        "federated detector\nscores flight window: risk p\nexplains with the\nregistered config + derived seed", *blue)
    box(ax, 0.29, 0.52, 0.25, 0.32, "Hyperledger Fabric 3.1",
        "EBAR record binds p to\nmodel, window, FL round,\nexplainer config, background\nchaincode rejects unregistered,\nexpired, skipped-counter records",
        *green)
    box(ax, 0.61, 0.52, 0.17, 0.32, "Regulator (Org2)",
        "only party that can\nregister explainer\nconfigurations\n(ExplainerRegistry)", *amber)
    box(ax, 0.81, 0.52, 0.17, 0.32, "Any auditor",
        "Replay Audit Protocol:\nfetch, check digests,\nrecompute score and\nexplanation: ACCEPT\nonly if bit-exact", *blue)
    arrow(ax, 0.225, 0.60, 0.285, 0.60, "Record\nDecision", dy=0.015)
    arrow(ax, 0.605, 0.60, 0.545, 0.60, "Register\nConfig", dy=0.015)
    ax.plot([0.415, 0.415, 0.895], [0.52, 0.46, 0.46], color="#4b5563", lw=1.4)
    arrow(ax, 0.895, 0.46, 0.895, 0.515)
    ax.text(0.655, 0.47, "auditor replays any decision from the ledger + content-addressed store", ha="center",
            va="bottom", fontsize=8.2, color="#4b5563")
    res = [
        (f"{N['EoneDTwoVOneSFour']} % -> {N['EoneDTwoEbarCfgOneSFour']} %", "explanation-shopping success\n(hash-only record -> EBAR, 1 approved config)"),
        (f"{N['EtwoBitExact']} / {N['EtwoReplays']}", "replays bit-exact across\nlaptop, container and cloud"),
        (f"{N['XfiveBftTotalPFifty']} ms (SmartBFT)", f"median cost of one audited decision\n(Raft: {N['XfiveRaftTotalPFifty']} ms, budget 20,000 ms)"),
    ]
    for i, (big, small) in enumerate(res):
        x = 0.04 + i * 0.32
        ax.text(x + 0.14, 0.31, big, ha="center", va="center", fontsize=15, weight="bold", color="#065f46")
        ax.text(x + 0.14, 0.19, small, ha="center", va="center", fontsize=8.6, color="#374151", linespacing=1.3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "graphical_abstract.pdf")
    fig.savefig(out / "graphical_abstract.png", dpi=300)
    print("wrote", out / "graphical_abstract.pdf", out / "graphical_abstract.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

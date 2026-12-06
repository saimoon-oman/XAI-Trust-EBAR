"""P11.3 schematic figures (vector): system architecture with EBAR, registries, CAS and RAP; RAP sequence diagram.
Content follows docs/A_Research_Plan.md §4.1-4.3 and the implemented chaincode (src/chain/fabric_v2)."""
from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from experiments.v2.analysis_common import SLOTS, plt, save

INK, INK2, EDGE = "#191919", "#666666", "#9c9c9c"
ORG = {"org1": SLOTS[0], "org2": SLOTS[1], "org3": SLOTS[2], "off": "#9c9c9c"}


def box(ax, x, y, w, h, title, body="", color=EDGE, fill="#ffffff", title_size=7, body_size=6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fill, ec=color, lw=1.0))
    ax.text(x + 1, y + h - 1.2, title, ha="left", va="top", fontsize=title_size, fontweight="bold", color=INK)
    if body:
        ax.text(x + 1, y + h - 1.2 - 2.6, body, ha="left", va="top", fontsize=body_size, color=INK2, linespacing=1.3)


def arrow(ax, a, b, text="", color=INK2, rad=0.0, off=(0, 1.0), size=6, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=size,
                color=INK, bbox=dict(fc="white", ec="none", pad=0.4))


def architecture() -> list[str]:
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")
    T, B = 6.3, 5.4   # title / body font sizes
    # operator side (Org1)
    ax.add_patch(FancyBboxPatch((0.5, 0.5), 30, 69, boxstyle="round,pad=0,rounding_size=1.2", fc="#f4f8fe", ec=ORG["org1"], lw=0.8))
    ax.text(1.8, 68.3, "Operator (Org1MSP)", fontsize=7, fontweight="bold", color=ORG["org1"], va="top")
    box(ax, 2, 51, 27, 12, "FL clients (15 depots)", "telemetry stays on site\n(raw-data locality);\nonly updates Δθ leave", title_size=T, body_size=B)
    box(ax, 2, 31, 27, 14, "Aggregator", "FedAvg / robust rules /\nRep-Gated (reads its anomaly-\nscore history from the ledger)", title_size=T, body_size=B)
    box(ax, 2, 2, 27, 23, "Scoring + explanation (edge)", "p = g_θ(w); trust s = 1 − p\nφ = Explain_cfg(g_θ, w, bg, seed)\nseed = H(cfgId), fixed\nEBAR: canonicalise, SHA-256\nwindow, φ, manifest → CAS", title_size=T, body_size=B)
    arrow(ax, (15.5, 51), (15.5, 45), "Δθ", off=(0, 0.6))
    arrow(ax, (15.5, 31), (15.5, 25), "θ, modelId", off=(0, 0.6))
    # Fabric channel
    ax.add_patch(FancyBboxPatch((35, 17), 31, 52.5, boxstyle="round,pad=0,rounding_size=1.2", fc="#fafafa", ec=EDGE, lw=0.8))
    ax.text(36.3, 68.3, "Fabric channel", fontsize=7, fontweight="bold", color=INK, va="top")
    ax.text(36.3, 65.3, "Raft-4 or SmartBFT-4 ordering;\nendorsement 2 of 3 orgs + MSP checks", fontsize=B, color=INK2, va="top")
    box(ax, 37, 48, 27, 12, "ModelRegistry", "modelId → round, aggId, hθ,\nupdRoot, anomalyScores_q", title_size=T, body_size=B)
    box(ax, 37, 34, 27, 11, "ExplainerRegistry", "cfgId → method, M, libHash,\nhBg, validity (Org2 only)", title_size=T, body_size=B)
    box(ax, 37, 19, 27, 12, "EBAR records", "key (uavId, ctr), ctr gap-free;\ncfgId and modelId must be\nregistered (+ BatchAnchor)", title_size=T, body_size=B)
    arrow(ax, (29, 40), (37, 54), "RegisterModel", rad=-0.2, off=(-1.5, 1.5))
    arrow(ax, (29, 15), (37, 21), "", rad=0.15)
    ax.text(35.5, 15.0, "RecordDecision", fontsize=6, color=INK, ha="left", va="center")
    # regulator, hospital, auditor
    box(ax, 71, 57, 28, 12, "Regulator (Org2MSP)", "approves explainer configs\nand background sets", color=ORG["org2"], title_size=T, body_size=B)
    box(ax, 74, 44, 25, 10, "Hospital (Org3MSP)", "endorses models;\nconsignee", color=ORG["org3"], title_size=T, body_size=B)
    arrow(ax, (71, 60), (64, 40), "", rad=0.1)
    ax.text(66.2, 50.0, "Register-\nExplainer-\nConfig", fontsize=5.2, color=INK, ha="left", va="center")
    box(ax, 71, 1, 28, 39, "Auditor: RAP (any org)", "1  read EBAR + registry entries\n2  fetch objects from CAS\n3  check hWin, hθ, hBg, hPhi\n4  recompute p′ and φ′\n5  ACCEPT iff bit-equal; else\n    TAMPER / NONDET + field\n6  counters gap-free\n    (omission evidence)", color=ORG["org3"], title_size=T, body_size=B)
    arrow(ax, (71, 30), (64, 26), "read", ls="--", off=(0, 0.5))
    # CAS
    box(ax, 35, 1, 31, 12, "Content-addressed store", "off-chain: window, θ, bg, φ, manifest;\naddress = SHA-256(canonical bytes)", title_size=T, body_size=B)
    arrow(ax, (29, 7), (35, 7), "put", off=(0, 0.5))
    arrow(ax, (71, 7), (66, 7), "get", off=(0, 0.5))
    return save(fig, "fig_architecture")


def rap_sequence() -> list[str]:
    lanes = [("Edge (Org1)", ORG["org1"]), ("CAS", ORG["off"]), ("Fabric ledger", INK2), ("Auditor (any org)", ORG["org3"])]
    X = [12, 37, 62, 88]
    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    for (name, c), x in zip(lanes, X):
        ax.add_patch(FancyBboxPatch((x - 10, 54), 20, 5, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=c, lw=1.0))
        ax.text(x, 56.5, name, ha="center", va="center", fontsize=7, fontweight="bold")
        ax.plot([x, x], [2, 54], color="#d0d0d0", lw=0.8, zorder=0)
    msgs = [  # (from, to, y, text)
        (0, 1, 50, "put window, φ, manifest  →  hWin, hPhi, casPtr"),
        (0, 2, 45.5, "RecordDecision(EBAR)  [endorse 2 of 3, order, commit]"),
        (2, 2, 41, "check: ctr = last + 1, cfgId and modelId registered, hBg matches"),
        (3, 2, 35, "GetHistory(uavId), registry entries for modelId, cfgId"),
        (2, 3, 31, "EBAR_1..n, ModelRegistry, ExplainerRegistry"),
        (3, 1, 26, "get(casPtr) → manifest → window, θ, bg, φ"),
        (3, 3, 21, "hash check: H(window) = hWin, H(θ) = hθ, H(bg) = hBg, H(φ) = hPhi"),
        (3, 3, 16, "recompute p′ = g_θ(window), φ′ = Explain_cfg(…, seed(cfgId))"),
        (3, 3, 11, "ACCEPT iff quant(p′) = p_q and canon(φ′) = canon(φ); else TAMPER / NONDET + field"),
        (3, 3, 6, "omission: counters gap-free over the mission window"),
    ]
    for a, b, y, t in msgs:
        if a == b:
            ax.add_patch(FancyBboxPatch((X[a] - 1.0, y - 1.6), 2.0, 3.2, boxstyle="square,pad=0", fc=lanes[a][1], ec="none", alpha=0.35))
            ax.text(X[a] - 2.5, y, t, ha="right", va="center", fontsize=6, color=INK, bbox=dict(fc="white", ec="none", pad=0.3))
        else:
            arrow(ax, (X[a], y), (X[b], y), "", color=INK2)
            ax.text((X[a] + X[b]) / 2, y + 0.6, t, ha="center", va="bottom", fontsize=6, color=INK,
                    bbox=dict(fc="white", ec="none", pad=0.3))
    ax.text(1, 46, "write path", rotation=90, fontsize=6.5, color=INK2, va="center")
    ax.text(1, 20, "audit path (RAP)", rotation=90, fontsize=6.5, color=INK2, va="center")
    ax.plot([2, 98], [38.3, 38.3], color=EDGE, lw=0.6, ls=":")
    return save(fig, "fig_rap_sequence")


def main() -> dict:
    return {"figures": architecture() + rap_sequence()}


if __name__ == "__main__":
    print(main())

"""Non-IID statistics for D2 (P03 acceptance): per-depot class histograms and pairwise Jensen-Shannon divergence.

    python tools/d2_noniid.py        # reads data/processed/px4sih/flights.csv, writes noniid.md next to it
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "processed" / "px4sih"
CLASSES = ("benign", "gps_spoofing", "replay", "sensor_dropout", "seal_tamper")


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def report(flights: pd.DataFrame) -> str:
    h = pd.crosstab(flights["depot"], flights["class"]).reindex(columns=CLASSES, fill_value=0)
    depots = list(h.index)
    js = pd.DataFrame(np.zeros((len(depots), len(depots))), index=depots, columns=depots)
    for a, b in combinations(depots, 2):
        js.loc[a, b] = js.loc[b, a] = js_divergence(h.loc[a].to_numpy(float), h.loc[b].to_numpy(float))
    off = js.to_numpy()[np.triu_indices(len(depots), 1)]
    lines = ["# D2 non-IID statistics", "", "## Flights per depot and class", "",
             "| depot | " + " | ".join(CLASSES) + " | total |", "|" + "---|" * (len(CLASSES) + 2)]
    lines += [f"| {d} | " + " | ".join(str(int(h.loc[d, c])) for c in CLASSES) + f" | {int(h.loc[d].sum())} |" for d in depots]
    lines += ["", "## Pairwise Jensen-Shannon divergence of class histograms (bits)", "",
              "| depot | " + " | ".join(map(str, depots)) + " |", "|" + "---|" * (len(depots) + 1)]
    lines += [f"| {a} | " + " | ".join(f"{js.loc[a, b]:.3f}" for b in depots) + " |" for a in depots]
    lines += ["", f"Mean pairwise JS = {off.mean():.3f} bits (min {off.min():.3f}, max {off.max():.3f}).", ""]
    return "\n".join(lines)


def main() -> int:
    flights = pd.read_csv(D / "flights.csv")
    text = report(flights)
    (D / "noniid.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

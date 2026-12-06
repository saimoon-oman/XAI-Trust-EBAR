"""X12 (exploratory): H2/H3 Wilcoxon families on E4 seeds 0-29 (E4 main seeds 0-9 + X12 seeds 10-29), Holm within
family exactly as pre-registered. Writes results/v2/tables/x12_tests.csv (both seed sets side by side) and
summary_x12.csv (counts of significant tests and every test whose significance changes)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments.v2.analysis_common import fl_table  # noqa: E402
from experiments.v2.analyze_e4 import h2_h3  # noqa: E402

T = ROOT / "results" / "v2" / "tables"


def main() -> None:
    e4 = fl_table("e4_main")
    x12 = fl_table("x12_e4_seeds")
    assert set(e4.seed) == set(range(10)) and set(x12.seed) == set(range(10, 30))
    both = pd.concat([e4, x12], ignore_index=True)
    keys = ["family", "attack", "f", "a", "b"]
    t10 = h2_h3(e4, "e4_s0-9")
    t30 = h2_h3(both, "e4_s0-29")
    m = t10[keys + ["n", "p_holm", "significant"]].merge(t30[keys + ["n", "p_holm", "significant"]], on=keys,
                                                         suffixes=("_10", "_30"))
    m = m.merge(t10[keys + ["mean_diff"]].rename(columns={"mean_diff": "mean_diff_10"}), on=keys)
    m = m.merge(t30[keys + ["mean_diff"]].rename(columns={"mean_diff": "mean_diff_30"}), on=keys)
    m["changed"] = m.significant_10 != m.significant_30
    m.to_csv(T / "x12_tests.csv", index=False)
    rows = []
    for fam, g in m.groupby("family"):
        rows.append({"family": fam, "tests": len(g), "sig_10": int(g.significant_10.sum()), "sig_30": int(g.significant_30.sum()),
                     "gained": int((~g.significant_10 & g.significant_30).sum()),
                     "lost": int((g.significant_10 & ~g.significant_30).sum()),
                     "sig30_a_better": int((g.significant_30 & (g.mean_diff_30 > 0)).sum()),
                     "sig30_a_worse": int((g.significant_30 & (g.mean_diff_30 < 0)).sum())})
    s = pd.DataFrame(rows)
    s.to_csv(T / "summary_x12.csv", index=False)
    print(s.to_string(index=False))
    print(m[m.changed].to_string(index=False))


if __name__ == "__main__":
    main()

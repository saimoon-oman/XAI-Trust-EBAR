"""E5 (RQ5, D8 + D5): H2 (3 robust vs FedAvg) and H3 (Rep-Gated vs 2 robust), Holm within dataset x attack x f."""
from __future__ import annotations

from experiments.v2.analysis_common import describe, fl_table, write_summary
from experiments.v2.analyze_e4 import h2_h3


def main() -> dict:
    d = fl_table("e5_secondary")
    write_summary(describe(d, ["dataset", "aggregator", "attack", "f"]), "e5")
    t = h2_h3(d, "e5", by_dataset=True)
    write_summary(t, "tests_e5")
    return {"n_tests": len(t), "significant": int(t.significant.sum())}


if __name__ == "__main__":
    print(main())

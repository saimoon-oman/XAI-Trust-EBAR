"""P11.6: regenerate every v2 summary table and figure from results/v2/tables in one command; log output hashes."""
from __future__ import annotations

import importlib
import json

from experiments.v2.analysis_common import FIG, ROOT, TAB, sha

MODULES = ["analyze_e1", "analyze_e2", "analyze_e3", "analyze_e4", "analyze_e5", "analyze_e6", "analyze_e7", "analyze_e8",
           "analyze_e9", "analyze_x", "diagrams"]


def main() -> int:
    for m in MODULES:
        out = importlib.import_module(f"experiments.v2.{m}").main()
        print(f"{m}: {out}")
    hashes = {p.name: sha(p) for p in sorted(FIG.glob("*")) if p.suffix in (".pdf", ".png")}
    hashes.update({p.name: sha(p) for p in sorted(TAB.glob("summary_*"))})
    (ROOT / "results/v2/figures/HASHES.json").write_text(json.dumps(hashes, indent=1, sort_keys=True) + "\n")
    print(f"{len(hashes)} outputs hashed -> results/v2/figures/HASHES.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

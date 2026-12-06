"""X10 / X11 raw -> results/v2/tables/summary_x10.csv, summary_x11.csv (means and SD over the 10 seeds)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, T = ROOT / "results" / "v2" / "raw", ROOT / "results" / "v2" / "tables"
pd.DataFrame([json.loads((RAW / "x10" / f"x10_{s}.json").read_text()) for s in ("cpu64", "cuda64", "cuda64_det", "cuda32")]) \
    .to_csv(T / "summary_x10.csv", index=False)
rows = [json.loads(l) for f in sorted((RAW / "x11").glob("x11_*.jsonl")) for l in f.read_text().splitlines() if l.strip()]
d = pd.DataFrame(rows).drop(columns=["hp"])
g = d.groupby(["dataset", "model"])[["f1_05", "f1_thr", "auroc", "auprc"]].agg(["mean", "std", "count"])
g.columns = [f"{a}_{b}" for a, b in g.columns]
g.reset_index().to_csv(T / "summary_x11.csv", index=False)
print(g.round(3).to_string())

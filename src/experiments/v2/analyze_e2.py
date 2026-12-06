"""E2 (RQ2): replay determinism table (local and cross-environment)."""
from __future__ import annotations

import pandas as pd

from experiments.v2.analysis_common import table, write_summary


def main() -> dict:
    loc = table("e2_rap_local").rename(columns={"env": "replay_env"}).assign(build_env="local")
    cross = table("e2_rap_cross")
    cols = ["build_env", "replay_env", "n", "bit_exact", "nondet", "tamper", "mean_ms", "p95_ms"]
    t = pd.concat([loc[[c for c in cols if c in loc]], cross[[c for c in cols if c in cross]]], ignore_index=True)
    t["replay_env"] = t.replay_env.replace({"venv": "local"})   # e2_rap_local "venv" = the local run in e2_rap_cross
    t = t.drop_duplicates(subset=["build_env", "replay_env", "n", "bit_exact", "mean_ms", "p95_ms"]).reset_index(drop=True)
    t["bit_exact_rate"] = t.bit_exact / t.n
    write_summary(t, "e2")
    return {"rows": len(t), "all_bit_exact": bool((t.bit_exact == t.n).all())}


if __name__ == "__main__":
    print(main())

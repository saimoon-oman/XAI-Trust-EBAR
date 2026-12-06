"""Merge E2 cross-environment results (P06.4) into results/v2/tables/e2_rap_cross.csv (no manual edits).

Sources: local replay table (e2_rap_local.csv), Kaggle job e2x summaries, the local replay of the Kaggle-built
set, and both environment fingerprints. Also diffs Kaggle's pip freeze against requirements-lock.txt.
    python tools/merge_e2x.py --kaggle-dir results/kaggle/e2x/v3/results/e2x/shard0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "v2" / "raw"
TAB = ROOT / "results" / "v2" / "tables"


def freeze(path: Path) -> dict:
    out = {}
    for l in path.read_text().splitlines():
        if "==" in l:
            k, v = l.split("==", 1)
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kaggle-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    k = a.kaggle_dir
    local = pd.read_csv(TAB / "e2_rap_local.csv").set_index("env")
    kenv = json.loads((k / "env.json").read_text())
    lenv = json.loads((RAW / "e2_rap" / "env_venv.json").read_text())
    rows = []
    def add(build, replay, src):
        rows.append({"build_env": build, "replay_env": replay, "n": src["n"], "bit_exact": src["bit_exact"], "nondet": src["nondet"],
                     "tamper": src["tamper"], "identical_records": src.get("identical_records", ""),
                     "bit_exact_rate": src["bit_exact"] / src["n"], "mean_ms": src["mean_ms"], "p95_ms": src["p95_ms"]})
    add("local", "local", {"n": int(local.loc["venv", "n"]), **{c: local.loc["venv", c] for c in ("bit_exact", "nondet", "tamper", "mean_ms", "p95_ms")}})
    add("local", "docker", {"n": int(local.loc["docker", "n"]), **{c: local.loc["docker", c] for c in ("bit_exact", "nondet", "tamper", "mean_ms", "p95_ms")}})
    add("local", "kaggle", json.loads((k / "replay_local_built_on_kaggle.json").read_text()))
    add("kaggle", "kaggle", json.loads((k / "replay_kaggle_built_on_kaggle.json").read_text()))
    add("kaggle", "local", json.loads((RAW / "e2_rap" / "replay_kaggle_built_on_local.json").read_text()))
    df = pd.DataFrame(rows)
    df["local_cpu"], df["kaggle_cpu"] = lenv["cpu_model"], kenv["cpu_model"]
    df["local_python"], df["kaggle_python"] = lenv["python"]["version"], kenv["python"]["version"]
    df.to_csv(TAB / "e2_rap_cross.csv", index=False)
    lock, kf = freeze(ROOT / "requirements-lock.txt"), freeze(k / "pip_freeze.txt")
    diff = {p: (lock.get(p), kf.get(p)) for p in sorted(set(lock) | set(kf)) if lock.get(p) != kf.get(p)}
    (RAW / "e2_rap" / "kaggle_pip_diff.json").write_text(json.dumps({"n_lock": len(lock), "n_kaggle": len(kf), "differences": diff}, indent=1) + "\n")
    print(df.drop(columns=["local_cpu", "kaggle_cpu"]).to_string(index=False))
    print(f"local CPU: {lenv['cpu_model']} | Kaggle CPU: {kenv['cpu_model']} | Python {lenv['python']['version']} vs {kenv['python']['version']}")
    print(f"pip freeze differences vs lock: {len(diff)}", {p: v for p, v in list(diff.items())[:8]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

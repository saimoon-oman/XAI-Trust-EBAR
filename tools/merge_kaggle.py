"""Merge and verify Kaggle job outputs (P08.4). Jobs: e1 (P06) and the FL grid jobs e3, e4, e5, e6, e9.

FL grid jobs: every config_hash of the pre-registered grid (run_grid expansion of the committed YAML) must have exactly
one final line (ok / diverged / invalid); runs that only errored are listed for a --skip-done rerun; duplicate final
lines must agree bit-for-bit on metrics (else: non-determinism problem); grid_hash must equal the committed YAML's hash.
Writes results/v2/raw/<grid>.jsonl, results/v2/tables/<grid>.csv and results/v2/raw/<job>_merge_report.json.

Checks (written to results/v2/raw/<job>_merge_report.json):
  * completeness: every (dataset, seed) cell of the job config has exactly one JSONL (or a logged failure);
  * every cell's config_hash equals the hash of the committed config;
  * an env fingerprint per shard; Kaggle pip freeze identical to requirements-lock.txt (differences listed).
Then copies the cells into results/v2/raw/<job>/ and builds the table with the experiment's own merge.

    python tools/merge_kaggle.py e1 --src results/kaggle/e1 results/kaggle/e1_rerun
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def freeze(path: Path) -> dict:
    return {l.split("==")[0].strip().lower().replace("_", "-"): l.split("==", 1)[1].strip()
            for l in path.read_text().splitlines() if "==" in l}


def merge_e1(srcs: list[Path]) -> int:
    from experiments.v2 import e1_shopping as e1
    c, chash = e1.config()
    expected = {(d, s) for d in c["datasets"] for s in c["seeds"]}
    found, problems, shards = {}, [], []
    lock = freeze(ROOT / "requirements-lock.txt")
    shard_dirs = [d for src in srcs for d in sorted(src.resolve().glob("s*/results/e1/shard*"))]
    for shard_dir in shard_dirs:
        st = json.loads((shard_dir / "status.json").read_text()) if (shard_dir / "status.json").exists() else {}
        env = json.loads((shard_dir / "env.json").read_text()) if (shard_dir / "env.json").exists() else None
        pip = freeze(shard_dir / "pip_freeze.txt") if (shard_dir / "pip_freeze.txt").exists() else {}
        pipdiff = {p: (lock.get(p), pip.get(p)) for p in set(lock) | set(pip) if lock.get(p) != pip.get(p)}
        shards.append({"source": str(shard_dir.relative_to(ROOT)), "shard": shard_dir.name, "hours": st.get("hours"), "env_present": env is not None,
                       "python": env["python"]["version"] if env else None, "cpu": env["cpu_model"] if env else None,
                       "bundle_sha": env.get("git_sha") if env else None, "pip_differences": len(pipdiff),
                       "failed_cells": [s for s in st.get("status", []) if s.get("rc") not in (0,)]})
        for f in sorted((shard_dir / "e1").glob("*_s*.jsonl")):
            meta = json.loads(f.with_suffix("").with_suffix(".meta.json").read_text())
            key = (f.stem.rsplit("_s", 1)[0], int(f.stem.rsplit("_s", 1)[1]))
            if key in found:
                problems.append(f"duplicate cell {key}")
            if meta["config_hash"] != chash:
                problems.append(f"{key}: config_hash {meta['config_hash'][:12]} != committed {chash[:12]}")
            found[key] = (f, meta)
    missing = sorted(expected - set(found))
    failed = {tuple(c["cell"]) for sh in shards for c in sh["failed_cells"]}
    superseded = sorted(k for k in failed if k in found)
    report = {"job": "e1", "config_hash": chash, "expected_cells": len(expected), "found_cells": len(found),
              "missing": missing, "problems": problems, "failed_then_rerun_ok": superseded,
              "failed_not_recovered": sorted(k for k in failed if k not in found), "shards": shards}
    out_raw = ROOT / "results" / "v2" / "raw" / "e1"
    out_raw.mkdir(parents=True, exist_ok=True)
    for key, (f, _) in sorted(found.items()):
        shutil.copy(f, out_raw / f.name)
        shutil.copy(f.with_suffix("").with_suffix(".meta.json"), out_raw / f.with_suffix("").with_suffix(".meta.json").name)
    (ROOT / "results" / "v2" / "raw" / "e1_merge_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("expected_cells", "found_cells", "missing", "problems", "failed_not_recovered")}, default=str))
    print(f"cells that failed in an earlier run and succeeded on rerun: {len(superseded)}")
    for s in shards:
        print(s)
    df = e1.merge(c, chash)
    table = ROOT / "results" / "v2" / "tables" / "e1_shopping.csv"
    print(f"{table.relative_to(ROOT)}: {len(df)} rows, sha256 {hashlib.sha256(table.read_bytes()).hexdigest()[:16]}")
    return 0 if not missing and not problems else 2


GRID_JOBS = {"e3": ["e3_detection"], "e4": ["e4_main", "e4_supp"], "e5": ["e5_secondary"], "e6": ["e6_validity"],
             "e9": ["e9_privacy"], "x13": ["x1_convergence", "x3_repgate_sens"], "x2": ["x2_dose"], "x6": ["x6_akrepw"], "x12": ["x12_e4_seeds"]}  # x*: exploratory (post-CP5)
FINAL = ("ok", "diverged", "invalid")


def _flat(line: dict) -> dict:
    m = line.get("metrics") or {}
    t = m.get("ttd") or {}
    row = {"block": line["block"], "seed": line["seed"], **{k: v for k, v in line["config"].items()},
           "status": line["status"], "f1": m.get("f1"), "auroc": m.get("auroc"), "accuracy": m.get("accuracy"),
           "ttd_median_s": t.get("median_s"), "ttd_p90_s": t.get("p90_s"), "ttd_detected": t.get("detected"),
           "ttd_attacked_flights": t.get("n_attacked_flights"), "false_alarms_per_flight_hour": m.get("false_alarms_per_flight_hour"),
           "valid_regime": line.get("valid_regime"), "dp_sigma": line.get("dp_sigma"), "seconds": line.get("seconds"),
           "per_class_f1": json.dumps(m.get("per_class_f1"), sort_keys=True) if m else None,
           "config_hash": line["config_hash"]}
    return row


def merge_grid(job: str, srcs: list[Path]) -> int:
    import pandas as pd
    from experiments.v2 import run_grid as G
    lock = freeze(ROOT / "requirements-lock.txt")
    shards = []
    for sd in sorted({p.parent for src in srcs for p in src.resolve().rglob("status.json")}):
        env = json.loads((sd / "env.json").read_text()) if (sd / "env.json").exists() else None
        pip = freeze(sd / "pip_freeze.txt") if (sd / "pip_freeze.txt").exists() else {}
        st = json.loads((sd / "status.json").read_text())
        shards.append({"source": str(sd.relative_to(ROOT)) if sd.is_relative_to(ROOT) else str(sd), "status": st.get("status"),
                       "hours": st.get("hours"), "cpu": env.get("cpu_model") if env else None,
                       "python": env["python"]["version"] if env else None, "bundle_sha": env.get("git_sha") if env else None,
                       "pip_differences": sorted(p for p in set(lock) | set(pip) if lock.get(p) != pip.get(p)) if pip else "no pip_freeze"})
    report = {"job": job, "grids": {}, "shards": shards}
    rc = 0
    for exp in GRID_JOBS[job]:
        c, ghash = G.load_config(f"{exp}.yaml")
        expected = {r["config_hash"]: r for r in G.expand(c)}
        final, errors, problems = {}, {}, []
        for src in srcs:
            for f in sorted(src.resolve().rglob(f"{exp}_shard*.jsonl")):
                for l in f.read_text().splitlines():
                    if not l.strip():
                        continue
                    line = json.loads(l)
                    h = line["config_hash"]
                    if h not in expected:
                        problems.append(f"unexpected config_hash {h[:12]} in {f.name}")
                        continue
                    if line.get("grid_hash") != ghash:
                        problems.append(f"{h[:12]}: grid_hash differs from the committed {exp}.yaml")
                    if line["status"] in FINAL:
                        if h in final and json.dumps(final[h].get("metrics"), sort_keys=True) != json.dumps(line.get("metrics"), sort_keys=True):
                            problems.append(f"{h[:12]}: two final results disagree (non-determinism)")
                        final.setdefault(h, line)
                    else:
                        errors.setdefault(h, []).append(line.get("error") or line["status"])
        missing = sorted(set(expected) - set(final))
        rep = {"grid_hash": ghash, "expected_runs": len(expected), "final_runs": len(final), "missing": len(missing),
               "missing_with_errors": {h[:12]: errors[h] for h in missing if h in errors},
               "statuses": {s: sum(l["status"] == s for l in final.values()) for s in FINAL},
               "problems": problems[:50], "n_problems": len(problems)}
        report["grids"][exp] = rep
        raw = ROOT / "results" / "v2" / "raw" / f"{exp}.jsonl"
        raw.write_text("".join(json.dumps(final[h], sort_keys=True) + "\n" for h in sorted(final)))
        table = ROOT / "results" / "v2" / "tables" / f"{exp}.csv"
        pd.DataFrame([_flat(final[h]) for h in sorted(final)]).to_csv(table, index=False)
        print(f"{exp}: {len(final)}/{len(expected)} final ({rep['statuses']}), missing {len(missing)}, problems {len(problems)}; "
              f"{table.relative_to(ROOT)} sha256 {hashlib.sha256(table.read_bytes()).hexdigest()[:16]}")
        if missing or problems:
            rc = 2
    (ROOT / "results" / "v2" / "raw" / f"{job}_merge_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    for s_ in shards:
        print({k: s_[k] for k in ("source", "hours", "cpu", "bundle_sha")}, "pip diffs:", s_["pip_differences"])
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job", choices=["e1", *GRID_JOBS])
    ap.add_argument("--src", type=Path, nargs="+", required=True, help="one or more download folders (first run, reruns)")
    a = ap.parse_args(argv)
    return merge_e1(a.src) if a.job == "e1" else merge_grid(a.job, a.src)


if __name__ == "__main__":
    raise SystemExit(main())

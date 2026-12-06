"""Grid runner for the v2 FL experiments (P07.4): YAML config -> run-configs -> JSONL results.

    python -m experiments.v2.run_grid CONFIG --count               # cells / runs per block vs A §5.5
    python -m experiments.v2.run_grid CONFIG --smoke --out X.jsonl # 1 seed, reduced grid (config's smoke:)
    python -m experiments.v2.run_grid CONFIG --shard 0/4 --skip-done done.jsonl --max-hours 10 --workers 4

Config: ``base`` (defaults) + ``blocks`` (each a ``grid`` of lists expanded as a Cartesian product, optional
``keep_if`` Python expression over the cell's keys, optional ``overrides``) + ``seeds``.
``smoke.blocks.<name>`` either narrows an existing block (dict of replacement lists) or defines a timing-only
block (``grid``/``overrides``). config_hash = sha256 of the sorted, compact JSON of the run config incl. seed.
Each JSONL line: experiment, block, config_hash, grid_hash, seed, config, status, metrics, trace, seconds,
env (python, numpy, cpu, git sha). Cells whose aggregator cannot run (validity) are written as status
"invalid" without running, so completeness counts them.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG_DIR = Path(__file__).resolve().parent / "configs"


def _norm(v):
    if isinstance(v, float) and math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def chash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path) -> tuple[dict, str]:
    p = Path(path)
    if not p.exists():
        p = CFG_DIR / path
    c = yaml.safe_load(p.read_text())
    return c, chash(json.loads(json.dumps(c, default=str).replace("Infinity", '"inf"')))


def _expand_block(base, block, seeds, name):
    grid = block.get("grid", {})
    keys = list(grid)
    out = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        cell = dict(zip(keys, combo))
        if block.get("keep_if") and not eval(block["keep_if"], {}, dict(base, **cell)):  # noqa: S307 (own config)
            continue
        cfg = {k: _norm(v) for k, v in dict(base, **cell, **block.get("overrides", {})).items()}
        for s in seeds:
            out.append({"block": name, "seed": int(s), "config": cfg, "config_hash": chash(dict(cfg, seed=int(s)))})
    return out


def expand(c: dict, smoke: bool = False) -> list[dict]:
    base, seeds, blocks = c["base"], c["seeds"], c["blocks"]
    if smoke:
        seeds = c["smoke"]["seeds"]
        runs = []
        for name, sb in c["smoke"]["blocks"].items():
            if name in blocks and "grid" not in sb:
                b = dict(blocks[name])
                b["grid"] = dict(b["grid"], **sb)
                runs += _expand_block(base, b, seeds, name)
            else:
                runs += _expand_block(base, sb, seeds, name)
        return runs
    return [r for name, b in blocks.items() for r in _expand_block(base, b, seeds, name)]


def executable(run: dict) -> bool:
    from fl import aggregators_v2 as AG
    cfg = run["config"]
    if cfg.get("mode", "fl") != "fl":
        return True
    K, f_hat = int(cfg.get("K", 15)), int(cfg["f_hat"] if cfg.get("f_hat") is not None else cfg.get("f", 0))
    agg = "krum" if cfg.get("rkrum_m") else cfg.get("aggregator", "fedavg")
    if AG.is_valid(agg, K, f_hat):
        return True
    return bool(cfg.get("allow_invalid")) and AG.is_executable(agg, K, f_hat)


def count(c: dict) -> dict:
    runs = expand(c)
    rep = {"experiment": c["experiment"], "blocks": {}, "total_runs": len(runs)}
    for name in c["blocks"]:
        rb = [r for r in runs if r["block"] == name]
        ex = sum(executable(r) for r in rb)
        rep["blocks"][name] = {"cells": len(rb) // len(c["seeds"]), "runs": len(rb), "executable": ex,
                               "not_executable": len(rb) - ex}
    rep["executable_runs"] = sum(b["executable"] for b in rep["blocks"].values())
    plan = c.get("expected_runs_plan") or 0
    rep["plan_runs"] = plan
    rep["diff_vs_plan_pct"] = round(100 * (rep["total_runs"] - plan) / plan, 1) if plan else None
    return rep


def env_info() -> dict:
    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:  # noqa: BLE001
        pass
    return {"python": platform.python_version(), "numpy": np.__version__, "cpu": cpu,
            "git_sha": os.environ.get("XAI_GIT_SHA", "")}


def _git_sha() -> str:
    try:
        import subprocess
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def run_one(job):
    run, exp, ghash, env = job
    from experiments.v2 import fl_data
    from fl import fl_v2
    line = {"experiment": exp, "block": run["block"], "config_hash": run["config_hash"], "grid_hash": ghash,
            "seed": run["seed"], "config": run["config"], "env": env}
    if not executable(run):
        return dict(line, status="invalid", seconds=0.0)
    t0 = time.perf_counter()
    try:
        data = fl_data.load(run["config"]["dataset"])
        res = fl_v2.run(data, run["config"], run["seed"])
    except Exception as exc:  # noqa: BLE001 (a failed run is recorded, not hidden)
        res = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}
    line.update(res)
    line["seconds"] = time.perf_counter() - t0
    return line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--skip-done", nargs="*", default=[])
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    c, ghash = load_config(a.config)
    if a.count:
        print(json.dumps(count(c), indent=1))
        return 0
    runs = expand(c, smoke=a.smoke)
    i, n = map(int, a.shard.split("/"))
    runs = runs[i::n]
    done = set()
    for p in a.skip_done:
        if Path(p).exists():
            done |= {json.loads(l)["config_hash"] for l in Path(p).read_text().splitlines() if l.strip()
                     and json.loads(l).get("status") in ("ok", "invalid", "diverged")}
    runs = [r for r in runs if r["config_hash"] not in done]
    # longest runs (TabTransformer) first for load balance; then group by dataset so worker caches are reused
    runs.sort(key=lambda r: (r["config"].get("model") != "tabtransformer", str(r["config"].get("dataset")),
                             r["block"], r["config_hash"]))
    out = a.out or ROOT / "results" / "v2" / "raw" / f"{c['experiment']}{'_smoke' if a.smoke else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(env_info(), git_sha=os.environ.get("XAI_GIT_SHA") or _git_sha())
    t0 = time.time()
    print(f"{c['experiment']}: {len(runs)} runs -> {out}", flush=True)
    jobs = [(r, c["experiment"], ghash, env) for r in runs]
    with open(out, "a") as fh:
        if a.workers > 1:
            from multiprocessing import get_context
            with get_context("fork").Pool(a.workers, maxtasksperchild=50) as pool:
                for line in pool.imap(run_one, jobs, chunksize=1):
                    fh.write(json.dumps(line, default=_norm) + "\n")
                    fh.flush()
                    if (time.time() - t0) / 3600 > a.max_hours:
                        print("max-hours reached; stopping", flush=True)
                        pool.terminate()
                        break
        else:
            for j in jobs:
                if (time.time() - t0) / 3600 > a.max_hours:
                    print("max-hours reached; stopping", flush=True)
                    break
                line = run_one(j)
                fh.write(json.dumps(line, default=_norm) + "\n")
                fh.flush()
                m = line.get("metrics") or {}
                print(f"  {line['block']:<14} {line['status']:<8} {line['seconds']:7.1f}s f1={m.get('f1', float('nan')):.3f} "
                      f"{ {k: v for k, v in line['config'].items() if k in ('dataset', 'model', 'mode', 'aggregator', 'attack', 'f', 'K', 'dp_eps', 'rkrum_m', 'set')} }",
                      flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

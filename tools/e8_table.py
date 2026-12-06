"""Build results/v2/tables/e8_faults.csv (+ e8_bins.csv) from results/v2/ledger/e8/<orderer>/<scenario>_rep<k>/ (P09.6).

Per run (measured round only; transactions binned by send time):
  phases     baseline = [first send, t_fault), fault = [t_fault, t_heal), recovery = [t_heal, last send]
  success    committed / submitted per phase and per 5 s bin (e8_bins.csv)
  latency    p50/p95/p99 of committed tx per phase (submit -> commit, ms)
  ttr_s      time-to-recover: start of the first 5 s bin after the heal whose p95 is within 20 % of the baseline p95
             (bins with no committed tx do not qualify); None if never within the observed 120 s
  valid      False if a peer/orderer container was not running when the run started (docker_inspect.json lists the
             running containers at run start); note also flags a container that was gone by the start of the next run
  errors     failed tx by type, parsed from caliper.log as in E7 (the connector's TxStatus carries no message);
             BAD_COUNTER = the UAV's previous record had not committed when the next one (20 s later) was simulated
    python tools/e8_table.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from e7_table import caliper_errors

ROOT = Path(__file__).resolve().parent.parent
E8 = ROOT / "results" / "v2" / "ledger" / "e8"
BIN = 5.0


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


BLOCKS = ("raft4", "bft", "bft_rep3")


def main() -> int:
    global BLOCKS
    tag = ""
    if len(sys.argv) > 1 and sys.argv[1] == "x4":   # X4 diagnostic block, written to its own CSVs
        BLOCKS, tag = ("bft_x4_n4diag",), "_x4"
    rows, bins = [], []
    up = {}
    for r in E8.glob("*/*_rep*"):
        if (r / "docker_inspect.json").exists():
            d = json.loads((r / "docker_inspect.json").read_text())
            up[r] = ({c["Name"].strip("/") for c in d if c["Name"].strip("/").startswith(("orderer", "peer"))},
                     (r / "docker_inspect.json").stat().st_mtime)
    for run in sorted(r for r in E8.glob("*/*_rep*") if r.parent.name in BLOCKS):  # bft_rep3: fresh network for the 5 rep-3 runs lost to the orderer4 OOM
        fj = run / "faults.json"
        lat_files = [f for f in (run / "lat").glob("*.lat.jsonl") if not f.name.startswith("warm_")] if (run / "lat").exists() else []
        if not fj.exists() or not lat_files:
            rows.append({"orderer": run.parent.name.split("_")[0], "block": run.parent.name, "run": run.name, "status": "incomplete"})
            continue
        f = json.loads(fj.read_text())
        L = [json.loads(l) for lf in lat_files for l in lf.read_text().splitlines() if l.strip()]
        df = pd.DataFrame(L)
        df["ts"] = df["t"] / 1000.0
        tf, th = f["t_fault"], f["t_heal"]
        df["phase"] = np.where(df.ts < tf, "baseline", np.where(df.ts < th, "fault", "recovery"))
        base_ok = df[(df.phase == "baseline") & df.ok]["ms"].to_numpy()
        base_p95 = pct(base_ok, 95)
        names, t0 = up.get(run, (set(), 0))
        full = max((len(n) for r, (n, _) in up.items() if r.parent == run.parent), default=0)
        everyone = set().union(*(n for r, (n, _) in up.items() if r.parent == run.parent))
        down = sorted(everyone - names)
        later = sorted((t, n) for r, (n, t) in up.items() if r.parent == run.parent and t > t0)
        gone_after = sorted(names - later[0][1]) if later else []
        note = "; ".join(x for x in (f"down at start: {', '.join(down)}" if down else "",
                                      f"gone by next run: {', '.join(gone_after)}" if gone_after else "") if x) or None
        row = {"orderer": f["orderer"], "block": run.parent.name, "scenario": f["scenario"], "rep": f["rep"], "targets": f["targets"], "status": "ok",
               "valid": len(names) == full and not down, "note": note,
               "submitted": len(df), "committed": int(df.ok.sum()), "fault_s": th - tf}
        for ph in ("baseline", "fault", "recovery"):
            d = df[df.phase == ph]
            ok = d[d.ok]["ms"].to_numpy()
            row[f"{ph}_success"] = float(d.ok.mean()) if len(d) else None
            for q in (50, 95, 99):
                row[f"{ph}_p{q}"] = pct(ok, q)
        # 5 s bins relative to the heal (negative = before)
        df["bin"] = np.floor((df.ts - th) / BIN).astype(int)
        ttr = None
        for b, d in df.groupby("bin"):
            ok = d[d.ok]["ms"].to_numpy()
            p95 = pct(ok, 95)
            bins.append({"orderer": f["orderer"], "scenario": f["scenario"], "rep": f["rep"], "bin_start_s_from_heal": b * BIN,
                         "submitted": len(d), "success": float(d.ok.mean()), "p95": p95})
            if ttr is None and b >= 0 and base_p95 is not None and p95 is not None and p95 <= 1.2 * base_p95:
                ttr = b * BIN
        row["ttr_s"] = ttr
        errs = caliper_errors(run / "caliper.log").get(run.name, {})
        n_fail = int((~df.ok).sum())
        if sum(errs.values()) < n_fail:
            errs = dict(errs, unclassified=n_fail - sum(errs.values()))
        row["errors"] = json.dumps(errs, sort_keys=True)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["valid"] = out["valid"].fillna(False).astype(bool)  # incomplete runs are not valid
    dst = ROOT / "results" / "v2" / "tables" / f"e8{tag}_faults.csv"
    out.to_csv(dst, index=False)
    pd.DataFrame(bins).to_csv(ROOT / "results" / "v2" / "tables" / f"e8{tag}_bins.csv", index=False)
    print(f"{dst.relative_to(ROOT)}: {len(out)} runs")
    if len(out) and "scenario" in out:
        cols = [c for c in ("baseline_success", "fault_success", "recovery_success", "baseline_p95", "fault_p95", "ttr_s") if c in out]
        print(out[out.valid].groupby(["orderer", "scenario"])[cols].median().round(2).to_string())
        print("invalid runs:", out[~out.valid][["orderer", "scenario", "rep", "note"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

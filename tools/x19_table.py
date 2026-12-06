"""X19 (exploratory, docs/preregistration.md "X15-X19"): larger multi-site run -> results/v2/tables/x19_*.csv.

Blocks under results/v2/ledger/x19/C/<raft4|bft>_<perf|fail>/. Rounds record_r<rate>_rep<k>/: committed, fail rate,
achieved tps, p50/p95/p99 submit->commit (ms, workload-side lat/*.lat.jsonl, warm-ups excluded), bytes per tx (as X13).
Fail blocks: the measured 180 s round is split by the logged events (before the stop request / until vm3c's
containers run again / after), by submit time; per phase: submitted, failed, p50, p99. Event times from
fail_events.log; recovery from recovery.log / block.log (org3 height and hash equal to org1's).
    python tools/x19_table.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
X19 = ROOT / "results" / "v2" / "ledger" / "x19" / "C"
T = ROOT / "results" / "v2" / "tables"
LABEL = re.compile(r"^record_r(\d+)_rep(\d+)$")


def lat(r: Path, warm: bool = False) -> list:
    pat = f"warm_{r.name}.w*.lat.jsonl" if warm else f"{r.name}.w*.lat.jsonl"
    return [json.loads(l) for f in sorted((r / "lat").glob(pat)) for l in f.read_text().splitlines() if l.strip()]


def ledger_bytes(f: Path) -> float:
    return float(f.read_text().split()[-1]) if f.exists() else float("nan")


def rtt(block: Path) -> float:
    txt = (block / "rtt.txt").read_text() if (block / "rtt.txt").exists() else ""
    v = [float(m.group(1)) for m in re.finditer(r"^\S+->\S+ rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", txt, re.M)]
    return float(np.mean(v)) if v else float("nan")


def main() -> None:
    rows, phases, events = [], [], []
    for orderer in ("raft4", "bft"):
        for kind in ("perf", "fail"):
            b = X19 / f"{orderer}_{kind}"
            if not b.exists():
                continue
            for r in sorted(p for p in b.iterdir() if p.is_dir() and LABEL.match(p.name)):
                m = LABEL.match(r.name)
                L = lat(r)
                if not L:
                    continue
                ok = [x for x in L if x["ok"]]
                ms = np.array([x["ms"] for x in ok], float)
                t0, t1 = min(x["t"] for x in L) / 1000, max(x["t"] for x in L) / 1000
                n_commit = len(ok) + sum(x["ok"] for x in lat(r, warm=True))
                growth = ledger_bytes(r / "ledger_after.txt") - ledger_bytes(r / "ledger_before.txt")
                rows.append({"orderer": orderer, "kind": kind, "offered": int(m.group(1)), "rep": int(m.group(2)),
                             "submitted": len(L), "committed": len(ok), "fail_rate": 1 - len(ok) / len(L),
                             "achieved_tps": len(ok) / (t1 - t0) if t1 > t0 else np.nan,
                             "p50": np.percentile(ms, 50) if len(ms) else np.nan, "p95": np.percentile(ms, 95) if len(ms) else np.nan,
                             "p99": np.percentile(ms, 99) if len(ms) else np.nan,
                             "bytes_per_tx": growth / n_commit if n_commit else np.nan, "rtt_ms": rtt(b)})
                if kind == "fail":
                    # phases by the logged events (deviation from the nominal 60 s windows, see log.md): before = submitted
                    # before the stop request; during = until vm3c's containers were started again; after = the rest
                    evs = {}
                    for line in (b / "fail_events.log").read_text().splitlines():
                        mm = re.match(r"^(\d+\.\d+) (.*)$", line)
                        if mm:
                            evs[mm.group(2).split(" (")[0]] = float(mm.group(1))
                    t_stop, t_back = evs["stop vm3c requested"], evs["containers started on vm3c"]
                    start = min(x["t"] for x in L) / 1000
                    for name, lo, hi in (("before", -1e18, t_stop), ("during", t_stop, t_back), ("after", t_back, 1e18)):
                        P = [x for x in L if lo <= x["t"] / 1000 < hi]
                        okp = np.array([x["ms"] for x in P if x["ok"]], float)
                        phases.append({"orderer": orderer, "phase": name, "from_s": round(max(lo, start) - start, 1),
                                       "to_s": round(min(hi, max(x["t"] for x in L) / 1000) - start, 1),
                                       "submitted": len(P), "failed": sum(not x["ok"] for x in P),
                                       "p50": np.percentile(okp, 50) if len(okp) else np.nan,
                                       "p99": np.percentile(okp, 99) if len(okp) else np.nan,
                                       "max": okp.max() if len(okp) else np.nan})
            if kind == "fail" and (b / "fail_events.log").exists():
                ev = {}
                for line in (b / "fail_events.log").read_text().splitlines():
                    mm = re.match(r"^(\d+\.\d+) (.*)$", line)
                    if mm:
                        ev[mm.group(2).split(" (")[0]] = float(mm.group(1))
                bl = (b / "block.log").read_text() if (b / "block.log").exists() else ""
                cu = re.search(r"org3 caught up: (\S+) (\S+) \(check (\d+)\)", bl)
                ms0 = min(json.loads(l)["t"] for f in sorted((b / "record_r25_rep1" / "lat").glob("record_r25_rep1.w*.lat.jsonl"))
                          for l in f.read_text().splitlines() if l.strip()) / 1000
                events.append({"orderer": orderer, "measured_start": ms0,
                               **{k.replace(" ", "_") + "_offset_s": round(v - ms0, 1) for k, v in ev.items()
                                  if not k.startswith(("caliper_started", "measured_start"))},
                               "caught_up": bool(cu), "caught_up_height": int(cu.group(1)) if cu else None,
                               "caught_up_check": int(cu.group(3)) if cu else None})
    df = pd.DataFrame(rows).sort_values(["orderer", "kind", "offered", "rep"])
    df.to_csv(T / "x19_ledger.csv", index=False)
    perf = df[df.kind == "perf"]
    if len(perf):
        s = perf.groupby(["orderer", "offered"]).agg(p50=("p50", "median"), p95=("p95", "median"), p99=("p99", "median"),
                                                     p99_max=("p99", "max"), fail_pct=("fail_rate", lambda v: 100 * v.median()),
                                                     fail_pct_max=("fail_rate", lambda v: 100 * v.max()), tps=("achieved_tps", "median"),
                                                     rtt_ms=("rtt_ms", "first"), reps=("rep", "count")).reset_index()
        e7 = pd.read_csv(T / "e7_ledger.csv")
        e7 = e7[(e7.policy == "default") & (e7["mode"] == "record")].groupby(["orderer", "offered"]).agg(
            laptop_p50=("p50", "median"), laptop_p99=("p99", "median"), laptop_fail_pct=("fail_rate", lambda v: 100 * v.median())).reset_index()
        e7["orderer"] = e7.orderer.replace({"raft4_default": "raft4", "bft_default": "bft"})
        s = s.merge(e7, on=["orderer", "offered"], how="left")
        s.to_csv(T / "summary_x19.csv", index=False)
        print(s.round(1).to_string(index=False))
    if phases:
        pd.DataFrame(phases).to_csv(T / "x19_fail_phases.csv", index=False)
        print(pd.DataFrame(phases).round(1).to_string(index=False))
    if events:
        pd.DataFrame(events).to_csv(T / "x19_fail_events.csv", index=False)
        print(pd.DataFrame(events).to_string(index=False))


if __name__ == "__main__":
    main()

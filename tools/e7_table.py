"""Build results/v2/tables/e7_ledger.csv from results/v2/ledger/e7/<orderer>_<policy>/ (P09.5).

Per measured round (label <mode>_r<rate>_rep<k>; warm-up rounds excluded):
  achieved_tps  committed tx / (last send - first send) of the round
  p50/p95/p99   submit->commit latency (ms) of committed tx (workload-side timing, lat/*.lat.jsonl)
  fail_rate     failed / submitted
  cpu_peak, mem_peak  max over peer/orderer containers of docker stats samples inside the round window (CPU %, MiB)
  degraded      container(s) OOM-killed before the round ended or within 60 s after its last send (commits in flight)
  bytes_per_record    per mode: mean over the 3 peers of ledger growth (du -sb ledgersData) / committed tx of all
                      rounds of that mode (warm-ups included, they also commit); for batch mode also per anchored
                      record (/ 32)
Analytic model (A §5.7) for comparison: canonical-JSON EBAR size (payload only, from setup.json fields).
    python tools/e7_table.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
E7 = ROOT / "results" / "v2" / "ledger" / "e7"
LABEL = re.compile(r"^(record|batch)_r(\d+)_rep(\d+)$")
BLOCKS = ["raft4_default", "raft4_and3", "bft_default", "bft_and3"]


def _mem_mib(s: str) -> float:
    v = s.split("/")[0].strip()
    num = float(re.match(r"[\d.]+", v).group())
    unit = v[len(re.match(r"[\d.]+", v).group()):].strip()
    return num * {"B": 1 / 2**20, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}.get(unit, 1)


def stats(block: Path) -> pd.DataFrame:
    rows = []
    p = block / "docker_stats.log"
    if not p.exists():
        return pd.DataFrame(columns=["t", "name", "cpu", "mem"])
    for line in p.read_text().splitlines():
        try:
            t, js = line.split(" ", 1)
            d = json.loads(js)
        except ValueError:
            continue
        if re.match(r"^(peer|orderer)", d["Name"]):
            rows.append({"t": float(t), "name": d["Name"], "cpu": float(d["CPUPerc"].rstrip("%")), "mem": _mem_mib(d["MemUsage"])})
    return pd.DataFrame(rows)


FAIL = re.compile(r"Failed to perform submit transaction \[(\w+)\] using arguments \[(.*?)\],\s+with error: (\w+): \d+ (\w+)")
CC = re.compile(r"chaincode response \d+, ([A-Z_]+)")


def caliper_errors(log: Path) -> dict:
    """label -> {error type: count}. Type = chaincode reject code if given in the Details line, else gRPC status."""
    out: dict = {}
    if not log.exists():
        return out
    lines = log.read_text(errors="replace").splitlines()
    for i, l in enumerate(lines):
        m = FAIL.search(l)
        if not m:
            continue
        fn, args, _, status = m.groups()
        lab = re.search(r'"uavId":"([A-Za-z0-9_]+?)-w\d+' if fn == "RecordDecision" else r"^([A-Za-z0-9_]+?)-w\d+-b", args)
        typ = status
        for nxt in lines[i + 1:i + 3]:
            c = CC.search(nxt)
            if c:
                typ = c.group(1)
                break
        if lab:
            d = out.setdefault(lab.group(1), {})
            d[typ] = d.get(typ, 0) + 1
    return out


def ledger(f: Path) -> float:
    vals = [int(l.split()[1]) for l in f.read_text().splitlines() if len(l.split()) == 2]
    return float(np.mean(vals)) if vals else float("nan")


def kills(block: Path, st: pd.DataFrame) -> dict:
    """Containers (peer/orderer) not running at the end of the block -> time of their last docker-stats sample."""
    f = block / "containers_end.txt"
    dead = [l.split()[0] for l in f.read_text().splitlines() if re.match(r"^(peer|orderer)", l) and " Up " not in l] if f.exists() else []
    return {n: float(st[st.name == n].t.max()) for n in dead if len(st) and (st.name == n).any()}


def main() -> int:
    out = []
    for name in BLOCKS:
        b = E7 / name
        if not b.exists():
            continue
        orderer, policy = name.split("_", 1)
        st = stats(b)
        killed = kills(b, st)
        for mode in ("record", "batch"):
            m = b / mode
            lat = {f.name.split(".w")[0]: [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
                   for f in sorted((m / "lat").glob("*.lat.jsonl"))}
            committed_all = sum(x["ok"] for L in lat.values() for x in L)
            growth = ledger(m / "ledger_after.txt") - ledger(m / "ledger_before.txt") if (m / "ledger_after.txt").exists() else float("nan")
            bpr = growth / committed_all if committed_all else float("nan")
            cerr = caliper_errors(m / "caliper.log")
            for label, L in sorted(lat.items()):
                mm = LABEL.match(label)
                if not mm or not L:
                    continue
                ok = [x for x in L if x["ok"]]
                t0, t1 = min(x["t"] for x in L) / 1000, max(x["t"] for x in L) / 1000
                ms = np.array([x["ms"] for x in ok], float)
                win = st[(st.t >= t0) & (st.t <= t1 + 5)] if len(st) else st
                errs = cerr.get(label, {})
                n_fail = len(L) - len(ok)
                if sum(errs.values()) < n_fail:
                    errs = dict(errs, unclassified=n_fail - sum(errs.values()))
                out.append({"orderer": orderer, "policy": policy, "mode": mm.group(1), "offered": int(mm.group(2)),
                            "rep": int(mm.group(3)), "submitted": len(L), "committed": len(ok),
                            "achieved_tps": len(ok) / (t1 - t0) if t1 > t0 else float("nan"),
                            "records_per_s": (len(ok) * (32 if mm.group(1) == "batch" else 1)) / (t1 - t0) if t1 > t0 else float("nan"),
                            "p50": float(np.percentile(ms, 50)) if len(ms) else None,
                            "p95": float(np.percentile(ms, 95)) if len(ms) else None,
                            "p99": float(np.percentile(ms, 99)) if len(ms) else None,
                            "fail_rate": 1 - len(ok) / len(L),
                            "cpu_peak": float(win.cpu.max()) if len(win) else None,
                            "mem_peak": float(win.mem.max()) if len(win) else None,
                            "bytes_per_record": bpr if mm.group(1) == "record" else bpr / 32,
                            "bytes_per_tx": bpr, "errors": json.dumps(errs, sort_keys=True),
                            "degraded": ";".join(f"{n} OOM-killed" for n, tk in killed.items() if tk <= t1 + 60) or None})
    df = pd.DataFrame(out).sort_values(["orderer", "policy", "mode", "offered", "rep"])
    dst = ROOT / "results" / "v2" / "tables" / "e7_ledger.csv"
    df.to_csv(dst, index=False)
    # analytic payload model (A §5.7): canonical JSON of one EBAR record
    setup = next((json.loads((E7 / n / "setup.json").read_text()) for n in BLOCKS if (E7 / n / "setup.json").exists()), None)
    if setup:
        h = "0" * 64
        rec = {"v": 2, "uavId": "uav-000001", "ctr": 1, "tsClient": 1796190000000, "p_q": 500000, "hWin": h,
               "modelId": setup["modelId"], "round": setup["round"], "aggId": setup["aggId"], "cfgId": setup["cfgId"],
               "hBg": setup["hBg"], "hPhi": h, "hCtx": h, "casPtr": h}
        payload = len(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode())
        (ROOT / "results" / "v2" / "tables" / "e7_storage_model.json").write_text(json.dumps({
            "analytic_payload_bytes_per_record": payload,
            "note": "canonical-JSON EBAR payload only; measured bytes_per_record includes block, envelope, endorsements and certificates"},
            indent=1) + "\n")
    print(f"{dst.relative_to(ROOT)}: {len(df)} rows")
    print(df.groupby(["orderer", "policy", "mode", "offered"])[["achieved_tps", "p50", "p95", "p99", "fail_rate"]].median().round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

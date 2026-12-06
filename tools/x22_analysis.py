"""X22 analysis (docs/preregistration.md "X22"): per-round failures, block growth and orderer event classes.

    python tools/x22_analysis.py            # reads results/v2/ledger/x22/<arm>/, writes results/v2/tables/x22_*.csv
    python tools/x22_analysis.py x23        # same analysis for X23 (results/v2/ledger/x23/, tables x23_*.csv)

Event classes (fixed in the pre-registration, matched on orderer log lines):
  view_change   view-change, complaint or leader-monitor events (sign of a view-change loop)
  pool          request-pool saturation or broadcast rejected (SERVICE_UNAVAILABLE / failed to submit request)
  sync          orderer or peer catch-up / synchronisation
  forward       a request timed out at a follower and was forwarded to the leader (overload symptom, not a class
                of its own in the pre-registration; reported for context)
  decide        a block was decided (consensus progress)
Crash/OOM comes from inspect.txt (restart count, OOMKilled).
Reading (a): reproduced if a probe round after the second 200 tx/s round has >= 90 % failed submissions and no peer
height grows during it.
"""
from __future__ import annotations

import csv
import gzip
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
EXP = sys.argv[1] if len(sys.argv) > 1 else "x22"
BASE = ROOT / "results" / "v2" / "ledger" / EXP
TAB = ROOT / "results" / "v2" / "tables"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
CLASSES = {
    "view_change": re.compile(r"[Vv]iew ?[Cc]hange|changing view|startView|[Cc]omplain|LeaderMonitor|heartbeat timeout",),
    "pool": re.compile(r"pool (is )?full|SERVICE_UNAVAILABLE|failed to submit request"),
    "sync": re.compile(r"\b[Ss]ync(hroniz|ing|ed)?\b|catch.?up|[Pp]ulling block|BlockPuller"),
    "forward": re.compile(r"timeout expired, forwarding request to leader"),
    "decide": re.compile(r"\] decide ->"),
}
ROUND = re.compile(r"^(\S+) caliper (\S+) r(\d+) (start|exit)")


def ts(s: str) -> float:
    s = s.rstrip("Z")
    if "." in s:
        a, b = s.split(".", 1)
        s = f"{a}.{b[:6]}"
        fmt = "%Y-%m-%dT%H:%M:%S.%f"
    else:
        fmt = "%Y-%m-%dT%H:%M:%S"
    return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()


def rounds(arm: Path):
    out, cur = [], {}
    for line in (arm / "block.log").read_text().splitlines():
        m = ROUND.match(line)
        if not m:
            continue
        t, tag, rate, what = m.groups()
        if what == "start":
            cur[tag] = (ts(t), int(rate))
        else:
            t0, r = cur.pop(tag)
            out.append({"tag": tag, "rate": r, "t0": t0, "t1": ts(t)})
    return out


def caliper_counts(d: Path):
    succ = fail = None
    for line in (d / "caliper.log").read_text(errors="replace").splitlines():
        m = re.match(r"^\| (record_r\d+_rep\d+)\s+\| (\d+)\s+\| (\d+)\s+\|", line)
        if m:
            succ, fail = int(m.group(2)), int(m.group(3))
    return succ, fail


def heights(arm: Path):
    rows = []
    for line in (arm / "heights.log").read_text().splitlines():
        p = line.split()
        if len(p) == 8:
            rows.append((float(p[0]), [None if x == "NA" else int(x) for x in p[1:]]))
    return rows


def growth(hs, t0, t1, i):
    vals = [h[i] for t, h in hs if t0 <= t <= t1 and h[i] is not None]
    return (max(vals) - min(vals)) if vals else None


def events(arm: Path):
    ev = []  # (time, orderer, class)
    for f in sorted((arm / "logs").glob("orderer*.log*")):
        op = gzip.open if f.suffix == ".gz" else open
        name = f.name.split(".example")[0]
        with op(f, "rt", errors="replace") as fh:
            for line in fh:
                if not line[:4].isdigit():
                    continue
                line = ANSI.sub("", line)
                for c, pat in CLASSES.items():
                    if pat.search(line):
                        ev.append((ts(line.split(" ", 1)[0]), name, c))
    return ev


START_VIEW = re.compile(r"startView -> Starting view with number (\d+), sequence (\d+)")
LEADER = re.compile(r"(?:leader is|complaining about leader:|forwarding request to leader:) (\d+)")


def views(arm: Path, probe_t0: float):
    """Per orderer: last view started, when, and the leader it named most often after probe_t0."""
    rows = []
    for f in sorted((arm / "logs").glob("orderer*.log*")):
        op = gzip.open if f.suffix == ".gz" else open
        name = f.name.split(".example")[0]
        last, leaders, selfleader = None, {}, 0
        with op(f, "rt", errors="replace") as fh:
            for line in fh:
                if not line[:4].isdigit():
                    continue
                line = ANSI.sub("", line)
                m = START_VIEW.search(line)
                if m:
                    last = (int(m.group(1)), int(m.group(2)), line.split(" ", 1)[0][:19])
                if ts(line.split(" ", 1)[0]) >= probe_t0:
                    m = LEADER.search(line)
                    if m:
                        leaders[m.group(1)] = leaders.get(m.group(1), 0) + 1
                    if "this node is the leader" in line:
                        selfleader += 1
        top = max(leaders, key=leaders.get) if leaders else ("self" if selfleader else "")
        rows.append({"arm": arm.name, "orderer": name, "last_view": last[0] if last else None,
                     "last_view_seq": last[1] if last else None, "last_view_time": last[2] if last else "",
                     "leader_named_after_overload": top, "self_leader_lines": selfleader})
    return rows


COMMIT = re.compile(r"Committed block \[(\d+)\] with (\d+) trans")
INVALID = re.compile(r"marked as invalid by .*?Reason code \[(\w+)\]")


def drain(arm: Path, probe_t0: float, t_end: float):
    """Org1 peer after probe_t0: blocks and transactions committed, invalid codes, last commit and quiet minutes."""
    f = next((arm / "logs").glob("peer0.org1*.log*"))
    op = gzip.open if f.suffix == ".gz" else open
    blocks = txs = 0
    inv, last = {}, None
    with op(f, "rt", errors="replace") as fh:
        for line in fh:
            if not line[:4].isdigit():
                continue
            t = ts(line.split(" ", 1)[0])
            if t < probe_t0:
                continue
            line = ANSI.sub("", line)
            m = COMMIT.search(line)
            if m:
                blocks += 1
                txs += int(m.group(2))
                last = t
            m = INVALID.search(line)
            if m:
                inv[m.group(1)] = inv.get(m.group(1), 0) + 1
    return {"arm": arm.name, "blocks_after_probe1": blocks, "txs_after_probe1": txs,
            "duplicate_txid_after_probe1": inv.get("DUPLICATE_TXID", 0),
            "other_invalid_after_probe1": sum(v for k, v in inv.items() if k != "DUPLICATE_TXID"),
            "quiet_min_at_end": round((t_end - last) / 60, 1) if last else round((t_end - probe_t0) / 60, 1)}


def main() -> int:
    TAB.mkdir(parents=True, exist_ok=True)
    out = []
    for arm in sorted(p for p in BASE.iterdir() if p.is_dir()):
        rs, hs, ev = rounds(arm), heights(arm), events(arm)
        inspect = (arm / "inspect.txt").read_text() if (arm / "inspect.txt").exists() else ""
        restarts = sum(int(x) for x in re.findall(r"restarts=(\d+)", inspect))
        ooms = inspect.count("oom=true")
        for r in rs:
            succ, fail = caliper_counts(arm / r["tag"])
            row = {"arm": arm.name, "round": r["tag"], "rate": r["rate"], "succ": succ, "fail": fail,
                   "fail_pct": round(100 * fail / (succ + fail), 1) if succ is not None and succ + fail else None,
                   "duration_s": round(r["t1"] - r["t0"], 1)}
            for i, n in enumerate(["p1", "p2", "p3", "o1", "o2", "o3", "o4"]):
                row[f"grow_{n}"] = growth(hs, r["t0"], r["t1"], i)
            for c in CLASSES:
                row[c] = sum(1 for t, _, k in ev if k == c and r["t0"] <= t <= r["t1"])
            row["restarts_arm"], row["oom_arm"] = restarts, ooms
            out.append(row)
    with (TAB / f"{EXP}_rounds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    summ = []
    for arm in sorted({r["arm"] for r in out}):
        rr = [r for r in out if r["arm"] == arm]
        tags = [r["round"] for r in rr]
        after = rr[tags.index("record_r200_rep2") + 1:] if "record_r200_rep2" in tags else []
        after = [r for r in after if r["round"].startswith("probe")]  # X23 recovery probes are reported per round
        stalled = [r for r in after if r["fail_pct"] is not None and r["fail_pct"] >= 90
                   and all((r[f"grow_{n}"] or 0) == 0 for n in ("p1", "p2", "p3"))]
        summ.append({"arm": arm, "probe_rounds": len(after), "stalled_probe_rounds": len(stalled),
                     "reproduced": bool(stalled), "max_probe_fail_pct": max((r["fail_pct"] or 0) for r in after) if after else None,
                     "view_change_total": sum(r["view_change"] for r in rr), "pool_total": sum(r["pool"] for r in rr),
                     "sync_total": sum(r["sync"] for r in rr), "restarts": rr[0]["restarts_arm"], "oom": rr[0]["oom_arm"]})
    with (TAB / f"summary_{EXP}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    vrows = []
    for arm in sorted(p for p in BASE.iterdir() if p.is_dir()):
        rs = rounds(arm)
        tags = [r["tag"] for r in rs]
        if "probe1" in tags:
            vrows += views(arm, rs[tags.index("probe1")]["t0"])
    with (TAB / f"{EXP}_views.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vrows[0]))
        w.writeheader()
        w.writerows(vrows)
    drows = []
    for arm in sorted(p for p in BASE.iterdir() if p.is_dir()):
        rs = rounds(arm)
        tags = [r["tag"] for r in rs]
        if "probe1" in tags:
            drows.append(drain(arm, rs[tags.index("probe1")]["t0"], rs[-1]["t1"]))
    with (TAB / f"{EXP}_drain.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drows[0]))
        w.writeheader()
        w.writerows(drows)
    for s in summ + vrows + drows:
        print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

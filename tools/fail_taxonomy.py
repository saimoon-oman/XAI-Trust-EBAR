"""Failure causes of ledger transactions (exploratory re-analysis X21, docs/preregistration.md "X21").

Reads every Caliper log under results/v2/ledger/{e7,x7,x13,x14,x19} and assigns each failed submission to the round in
which it was logged ("Started round N (label)"), warm-up rounds excluded. Causes, from the gateway error text:
  bad_counter     chaincode BAD_COUNTER: the UAV's previous record had not committed when this one was endorsed
  commit_timeout  CommitStatusError DEADLINE_EXCEEDED: no commit status within the client's 60 s deadline
  endorse         other EndorseError (no chaincode verdict), e.g. endorsement deadline or peer unavailable
  submit          SubmitError (ordering service did not accept the transaction)
  cancelled/other the rest
Check: per round, the number of classified failures equals the number of lat records with ok = false.
    python tools/fail_taxonomy.py   -> results/v2/tables/fail_taxonomy.csv, summary_fail_taxonomy.csv
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
L = ROOT / "results" / "v2" / "ledger"
T = ROOT / "results" / "v2" / "tables"
START = re.compile(r"Started round \d+ \(([^)]+)\)")
TS = re.compile(r"^\d{4}\.\d{2}\.\d{2}-\d{2}:\d{2}:\d{2}")
LABEL = re.compile(r"^(record|batch|plain|signed|anchor\w*)_r(\d+)_rep(\d+)$")
CAUSES = ("bad_counter", "commit_timeout", "endorse", "submit", "cancelled", "other")


def cause(block: str) -> str:
    if "BAD_COUNTER" in block:
        return "bad_counter"
    if "CommitStatusError" in block and "DEADLINE_EXCEEDED" in block:
        return "commit_timeout"
    if "EndorseError" in block:
        return "endorse"
    if "SubmitError" in block:
        return "submit"
    if "CANCELLED" in block:
        return "cancelled"
    return "other"


def parse(log: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    label, block = None, None

    def flush():
        if block is not None and label is not None:
            out.setdefault(label, dict.fromkeys(CAUSES, 0))[cause(block)] += 1

    for line in log.read_text(errors="ignore").splitlines():
        m = START.search(line)
        if m:
            flush(); block = None
            label = m.group(1)
            continue
        if "Failed to perform submit transaction" in line:
            flush()
            block = line[-400:]
        elif block is not None and not TS.match(line):
            block += "\n" + line[:400]
        elif block is not None and TS.match(line) and "error" not in line[:40]:
            flush(); block = None
    flush()
    return out


def lat_failures(lat_dir: Path, label: str) -> tuple[int, int]:
    recs = [json.loads(l) for f in lat_dir.glob(f"{label}.w*.lat.jsonl") for l in f.read_text().splitlines() if l.strip()]
    return len(recs), sum(not r["ok"] for r in recs)


def main() -> None:
    rows = []
    for log in sorted(L.glob("**/caliper.log")):
        rel = log.relative_to(L).parts
        exp = rel[0]
        if exp not in {"e7", "x7", "x13", "x14", "x19"} or "aborted" in rel or "oom" in "/".join(rel):
            continue
        parsed = parse(log)
        lat_root = log.parent / "lat" if (log.parent / "lat").exists() else None
        seen = {f.name.split(".w")[0] for f in lat_root.glob("*.lat.jsonl")} if lat_root else set()
        if not lat_root:
            seen = {d.name for d in log.parent.parent.iterdir() if d.is_dir()} & set(parsed) | {log.parent.name}
        for label in seen | set(parsed):
            c = parsed.get(label, dict.fromkeys(CAUSES, 0))
            m = LABEL.match(label)
            if not m:
                continue                                     # warm-up rounds
            lat_dir = log.parent / "lat"
            n, nfail = lat_failures(lat_dir, label)
            parts = list(rel[1:-1])
            if parts and LABEL.match(parts[-1]):
                parts = parts[:-1]                           # per-round folders (x7, x13, x14, x19)
            rows.append({"exp": exp, "block": "/".join(parts), "label": label, "mode": m.group(1),
                         "offered": int(m.group(2)), "rep": int(m.group(3)), "submitted": n, "failed_lat": nfail,
                         **c, "classified": sum(c.values())})
    for r in rows:                                           # ledger growth of the Org1 peer during the round
        d = L / r["exp"] / r["block"] / r["label"]
        if (d / "ledger_before.txt").exists() and (d / "ledger_after.txt").exists():
            r["ledger_growth_bytes"] = int((d / "ledger_after.txt").read_text().split()[-1]) - int((d / "ledger_before.txt").read_text().split()[-1])
    df = pd.DataFrame(rows).sort_values(["exp", "block", "mode", "offered", "rep"])
    df.to_csv(T / "fail_taxonomy.csv", index=False)
    g = df[df.submitted > 0].groupby(["exp", "block", "mode", "offered"])[["submitted", "failed_lat", *CAUSES]].sum().reset_index()
    for c in CAUSES:
        g[f"{c}_share"] = g[c] / g[list(CAUSES)].sum(axis=1).where(lambda v: v > 0)
    g.to_csv(T / "summary_fail_taxonomy.csv", index=False)
    bad = df[(df.submitted > 0) & (df.classified != df.failed_lat)]
    print(g[g.failed_lat > 0][["exp", "block", "mode", "offered", "submitted", "failed_lat", *CAUSES]].to_string(index=False))
    print(f"rounds: {len(df)}, rounds where classified != failed in lat: {len(bad)}")
    if len(bad):
        print(bad[["exp", "block", "label", "failed_lat", "classified"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()


def latex_table() -> None:
    """paper/journal/generated/tab_x21.tex: failure causes for the cells the paper discusses."""
    df = pd.read_csv(T / "fail_taxonomy.csv")
    sel = [
        ("E7 laptop, Raft-4, per record, 100/s", (df.exp == "e7") & (df.block == "raft4_default/record") & (df.offered == 100)),
        ("E7 laptop, Raft-4, per record, 150/s", (df.exp == "e7") & (df.block == "raft4_default/record") & (df.offered == 150)),
        ("E7 laptop, Raft-4, per record, 200/s", (df.exp == "e7") & (df.block == "raft4_default/record") & (df.offered == 200)),
        ("E7 laptop, SmartBFT-4, per record, 100/s", (df.exp == "e7") & (df.block == "bft_default/record") & (df.offered == 100)),
        ("E7 laptop, SmartBFT-4, per record, 150/s", (df.exp == "e7") & (df.block == "bft_default/record") & (df.offered == 150)),
        ("E7 laptop, SmartBFT-4, per record, 200/s", (df.exp == "e7") & (df.block == "bft_default/record") & (df.offered == 200)),
        ("E7 laptop, both orderers, batched, all rates", (df.exp == "e7") & df.block.str.endswith("default/batch")),
        ("X7 laptop, SmartBFT-4, EBAR, 50/s, one repetition", (df.exp == "x7") & (df.label == "record_r50_rep3") & df.block.str.startswith("bft")),
        ("X19 cloud, SmartBFT-4, 200/s, repetitions 1--2", (df.exp == "x19") & (df.block == "C/bft_perf") & (df.offered == 200) & (df.rep < 3)),
        ("X19 cloud, SmartBFT-4, repetition 3, all rates", (df.exp == "x19") & (df.block == "C/bft_perf") & (df.rep == 3)),
        ("X19 cloud, Raft-4, Org3 outage round", (df.exp == "x19") & (df.block == "C/raft4_fail")),
        ("X19 cloud, SmartBFT-4, Org3 outage round", (df.exp == "x19") & (df.block == "C/bft_fail")),
    ]
    n = lambda v: f"{int(v):,}".replace(",", "{,}")
    lines = []
    for name, m in sel:
        g = df[m]
        f = int(g.failed_lat.sum())
        oth = int(g[["endorse", "submit", "cancelled", "other"]].sum().sum())
        lines.append(f"{name} & {n(g.submitted.sum())} & {n(f)} & {n(g.bad_counter.sum())} & {n(g.commit_timeout.sum())} & {n(oth)} \\\\")
    out = ROOT / "paper" / "journal" / "generated" / "tab_x21.tex"
    out.write_text("% generated by tools/fail_taxonomy.py from results/v2/tables/fail_taxonomy.csv\n" + "\n".join(lines) + "\n\\bottomrule\n")
    print("wrote", out)


if __name__ == "__main__":
    latex_table()

"""D10 adapter: UAV-NIDD network intrusion dataset (Hadi et al., IEEE TNSE 2025; Zenodo 15125851, CC BY 4.0).

Network level (Wi-Fi/IP/MAVLink frame features), so it keeps its own feature space and model head,
like D3. Three capture cases: UAV (CSV), Access Point (XLSX), GCS (an XLSX file named ``.csv``).

Data-quality handling (logged in log.md):
  * read as latin-1 (stray non-UTF-8 bytes); rows without a Label (trailing binary garbage) are dropped;
  * the CSV headers of ``frame.time_epoch`` / ``frame.time_relative`` are swapped; we never use either
    as a feature;
  * identifiers that allow shortcut learning (addresses, BSSIDs, frame numbers, absolute times) are dropped;
    only numeric columns are kept.

Each attack class is ONE contiguous capture, so a split by episode cannot place a class in both train
and test. Split unit = contiguous 1,000-row block *inside* each label run; per run, blocks are split
chronologically 70/10/20. Results on D10 are therefore within-capture (stated as a limitation).

    python -m data.uav_nidd --build
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RAW, ROOT, write_processed

DS = "uav_nidd"
SRC = RAW / "uav_nidd" / "csv" / "UAV-NDD CSV"
INTERIM = ROOT / "data" / "interim" / "uav_nidd"
CASES = {"uav": "UAV-Case1-Label.csv", "access_point": "Access Point Case2 Label.xlsx", "gcs": "GSC Case3 Label .csv"}
BLOCK = 1000
CANON = {"normal": "Normal", "benign": "Normal", "ddos": "DDoS", "dos": "DoS", "bruteforce": "BruteForce", "udpflooding": "UDPFlooding",
         "icmpflooding": "ICMPFlooding", "mitm": "MITM", "jamming": "Jamming", "replay": "Replay",
         "fakelanding": "FakeLanding", "deauthentication": "Deauthentication", "scanning": "Scanning",
         "reconnaissance": "Reconnaissance", "reconnassiance": "Reconnaissance",  # source typo
         "eviltwin": "EvilTwin", "ewiltwin": "EvilTwin"}  # source typo


def canon_label(v) -> str | None:
    key = re.sub(r"[^a-z]", "", str(v).lower())
    return CANON.get(key)
DROP_RE = re.compile(r"(^frame\.(number|time_epoch|time_relative)$|addr|\.src$|\.dst$|bssid|\.ta$|\.ra$|\.sa$|\.da$|mac|^ip\.|^eth\.|timestamp|tsf|mactime|^Unnamed)", re.I)


def _is_xlsx(p: Path) -> bool:
    with p.open("rb") as f:
        return f.read(2) == b"PK"


def _xlsx_to_csv(src: Path, dst: Path) -> Path:
    """Stream an XLSX sheet to CSV with openpyxl read-only mode (bounded memory)."""
    from openpyxl import load_workbook
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return dst
    tmp = dst.with_suffix(".part")
    # pass a file handle: openpyxl rejects the GCS workbook by its misleading ".csv" extension
    with src.open("rb") as fh, tmp.open("w", newline="") as f:
        wb = load_workbook(fh, read_only=True, data_only=True)
        w = csv.writer(f)
        for row in wb.worksheets[0].iter_rows(values_only=True):
            w.writerow(["" if v is None else v for v in row])
        wb.close()
    tmp.replace(dst)
    return dst


def load_case(case: str) -> pd.DataFrame:
    p = SRC / CASES[case]
    if _is_xlsx(p):
        p = _xlsx_to_csv(p, INTERIM / f"{case}.csv")
    d = pd.read_csv(p, low_memory=False, encoding="latin-1")
    named = [c for c in d.columns if c.strip().lower() == "label"]
    if named:
        label_col = named[0]
    else:  # Access Point sheet: label column is headed "Normal"; accept it only if it holds class names
        label_col = d.columns[-1]
        vals = set(d[label_col].dropna().astype(str).unique())
        if not vals or any(canon_label(v) is None for v in vals):
            raise ValueError(f"{case}: no Label column and last column values {sorted(vals)[:8]} are not class names")
    d = d[d[label_col].notna()].rename(columns={label_col: "Label"})
    raw = d["Label"].astype(str)
    d["Label"] = raw.map(canon_label)
    unknown = sorted(set(raw[d["Label"].isna()]))
    if unknown:
        raise ValueError(f"{case}: unknown label spellings {unknown[:8]}")
    return d.reset_index(drop=True)


def build():
    wins, rows = [], []
    for case in CASES:
        d = load_case(case)
        feats = [c for c in d.columns if c != "Label" and not DROP_RE.search(c)]
        X = d[feats].apply(pd.to_numeric, errors="coerce")
        X = X.loc[:, X.notna().any()]
        run = (d["Label"] != d["Label"].shift()).cumsum().to_numpy()
        for r in np.unique(run):
            idx = np.flatnonzero(run == r)
            label = d["Label"].iat[idx[0]]
            for b, start in enumerate(range(0, len(idx), BLOCK)):
                rows.append({"flight_id": f"{case}/run{r:03d}/blk{b:05d}", "case": case, "run": f"{case}/run{r:03d}",
                             "class": label, "flight_label": int(label != "Normal"),
                             "duration_s": np.nan, "n_windows": len(idx[start:start + BLOCK]), "block": b})
        blk = np.empty(len(d), dtype=object)
        for r in np.unique(run):
            idx = np.flatnonzero(run == r)
            for b, start in enumerate(range(0, len(idx), BLOCK)):
                blk[idx[start:start + BLOCK]] = f"{case}/run{r:03d}/blk{b:05d}"
        w = X.copy()
        w.insert(0, "onset", np.nan)
        w.insert(0, "label", (d["Label"] != "Normal").astype(np.int8).to_numpy())
        w.insert(0, "attack_type", d["Label"].to_numpy())
        w.insert(0, "t_end", np.arange(len(d), dtype=float))
        w.insert(0, "t_start", np.arange(len(d), dtype=float))
        w.insert(0, "flight_id", blk)
        wins.append(w)
    windows = pd.concat(wins, ignore_index=True)
    flights = pd.DataFrame(rows)
    splits = {"train": [], "val": [], "test": []}
    for _, g in flights.groupby("run", sort=True):
        ids = g.sort_values("block")["flight_id"].tolist()
        n = len(ids)
        a, b = int(round(0.7 * n)), int(round(0.8 * n))
        if n >= 3:
            a, b = min(a, n - 2), min(max(b, a + 1), n - 1)
        splits["train"] += ids[:a]
        splits["val"] += ids[a:b]
        splits["test"] += ids[b:]
    splits = {k: sorted(v) for k, v in splits.items()}
    splits["method"] = (f"within each label run (one capture per attack class), contiguous {BLOCK}-row blocks split "
                        "chronologically 70/10/20; no block in two splits; results are within-capture")
    card = {
        "Dataset": "UAV-NIDD: A Dynamic Dataset for Cybersecurity and Intrusion Detection in UAV Networks (Hadi et al.)",
        "DOI": "Zenodo record 15125851; paper doi:10.1109/TNSE.2025.3553442",
        "Licence": "CC BY 4.0",
        "File": "UAV-NDD CSV.zip (three cases: UAV, Access Point, GCS)",
        "Feature space": "network frame features (numeric only; identifiers dropped); separate model head",
        "Labels": "13 classes incl. Jamming, replay, MITM, DoS/DDoS, FakeLanding; label = 1 unless Normal",
        "Caveat": "one capture per attack class -> within-capture split only; time columns mislabelled in source; trailing garbage rows dropped",
    }
    return write_processed(DS, windows, flights, splits, card)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    if a.build:
        print("written:", build())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fetch the public raw datasets used by the journal extension (P02.1).

Each dataset goes into its own folder under data/raw/ and is never edited afterwards.
Already-present files are skipped (resumable). A per-dataset file list with sha256 is
written to data/raw/<ds>/_FETCHED.tsv (data/raw is gitignored; the frozen manifest
data/MANIFEST.sha256 is built at CP2).

    python tools/fetch_raw_data.py alfa uav_nidd uav_sead rflymad_real

D1 (UAV Attack Dataset) needs an IEEE login and is placed manually by the user.
rflymad_real uses the Kaggle CLI with the user's token (permission given 2026-12-01);
the token is never read by this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "xai-trust-data-fetch/0.1"}
SEAD_REPO = "aykutkabaoglu/UAV-SEAD_State_Estimation_Anomaly_Dataset"
RFLY_REF = "xianglile/rflymad"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, dest: Path, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except Exception as exc:  # network errors: retry with backoff
            if attempt == retries - 1:
                raise RuntimeError(f"download failed: {url}: {exc}") from exc
            time.sleep(2 ** attempt * 3)


def write_index(ds_dir: Path, rel_paths: list[str]) -> None:
    with (ds_dir / "_FETCHED.tsv").open("w") as f:
        for rel in sorted(rel_paths):
            p = ds_dir / rel
            f.write(f"{sha256(p)}\t{p.stat().st_size}\t{rel}\n")


def safe_rel(path: str) -> str:
    parts = Path(path).parts
    if path.startswith("/") or ".." in parts:
        raise ValueError(f"unsafe path in remote listing: {path!r}")
    return path


def fetch_alfa() -> None:
    d = RAW / "alfa"
    meta = json.load(urllib.request.urlopen(urllib.request.Request(
        "https://api.figshare.com/v2/articles/12707963", headers=UA), timeout=60))
    names = []
    for f in meta["files"]:
        if f["name"] in ("processed.zip", "README.txt", "Version History.txt"):
            dest = d / f["name"]
            if not dest.exists():
                http_get(f["download_url"], dest)
            names.append(f["name"])
    write_index(d, names)


def fetch_uav_nidd() -> None:
    d = RAW / "uav_nidd"
    meta = json.load(urllib.request.urlopen(urllib.request.Request(
        "https://zenodo.org/api/records/15125851", headers=UA), timeout=60))
    names = []
    for f in meta["files"]:
        dest = d / safe_rel(f["key"])
        if not dest.exists():
            http_get(f["links"]["self"], dest)
        names.append(f["key"])
    write_index(d, names)


def fetch_uav_sead() -> None:
    """Annotated CSVs + mapping.json only (raw ULogs, 12 GB, are not needed)."""
    d = RAW / "uav_sead"
    meta = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/api/datasets/{SEAD_REPO}?blobs=true", headers=UA), timeout=120))
    wanted = [s["rfilename"] for s in meta["siblings"]
              if s["rfilename"] in ("mapping.json", "README.md") or s["rfilename"].startswith("csv_files_annotated/")]
    (d / "_REVISION.txt").parent.mkdir(parents=True, exist_ok=True)
    (d / "_REVISION.txt").write_text(meta.get("sha", "") + "\n")
    for i, rel in enumerate(wanted, 1):
        dest = d / safe_rel(rel)
        if not dest.exists():
            url = f"https://huggingface.co/datasets/{SEAD_REPO}/resolve/{meta['sha']}/{urllib.parse.quote(rel)}"
            http_get(url, dest)
        if i % 100 == 0:
            print(f"uav_sead {i}/{len(wanted)}", file=sys.stderr, flush=True)
    write_index(d, wanted)


def fetch_rflymad_real(index_csv: Path) -> None:
    """Real-Sensors + Real-No_Fault: ULogs and per-flight TestInfo/txt label files only."""
    d = RAW / "rflymad"
    kaggle = ROOT / ".venv" / "bin" / "kaggle"
    wanted = []
    with index_csv.open() as f:
        for row in csv.reader(f):
            if not row or not row[0].startswith(("Real-Sensors/", "Real-No_Fault/")):
                continue
            name = row[0].rsplit("/", 1)[-1]
            if name.endswith((".ulg", ".xlsx", ".txt")):
                wanted.append(safe_rel(row[0]))
    for i, rel in enumerate(wanted, 1):
        dest = d / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(4):
                # the Kaggle CLI recreates the file's full dataset path under -p, so pass the dataset root
                r = subprocess.run([str(kaggle), "datasets", "download", RFLY_REF, "-f", rel,
                                    "-p", str(d), "--unzip", "-q"],
                                   capture_output=True, text=True)
                if r.returncode == 0 and dest.exists():
                    break
                zipped = dest.parent / (dest.name + ".zip")  # older CLI versions keep a per-file zip
                if zipped.exists():  # some CLI versions keep the per-file zip
                    import zipfile
                    with zipfile.ZipFile(zipped) as z:
                        for m in z.namelist():
                            safe_rel(m)
                        z.extractall(dest.parent)
                    zipped.unlink()
                    if dest.exists():
                        break
                time.sleep(2 ** attempt * 3)
            else:
                raise RuntimeError(f"kaggle download failed: {rel}: {r.stderr.strip()[:300]}")
        if i % 25 == 0:
            print(f"rflymad {i}/{len(wanted)}", file=sys.stderr, flush=True)
    write_index(d, wanted)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+", choices=["alfa", "uav_nidd", "uav_sead", "rflymad_real"])
    ap.add_argument("--rfly-index", type=Path, help="CSV listing from `kaggle datasets files xianglile/rflymad -v` (all pages)")
    a = ap.parse_args(argv)
    for ds in a.datasets:
        print(f"== {ds}", file=sys.stderr, flush=True)
        if ds == "rflymad_real":
            if not a.rfly_index:
                ap.error("rflymad_real needs --rfly-index")
            fetch_rflymad_real(a.rfly_index)
        else:
            {"alfa": fetch_alfa, "uav_nidd": fetch_uav_nidd, "uav_sead": fetch_uav_sead}[ds]()
        print(f"== {ds} done", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

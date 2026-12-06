"""Build the private Kaggle code+data bundle (P08.1): kaggle/bundle/xai-trust-code-<sha>.zip + dataset-metadata.json.

Contents: src/ (no node_modules / __pycache__), requirements-lock.txt, tools/env_fingerprint.py, the processed
datasets needed by Kaggle jobs (D2 px4sih, D1 uav_attack: CC BY 4.0, redistribution allowed with attribution;
the Kaggle dataset stays PRIVATE), D5 synthetic telemetry (ours), the E2 record set with its CAS, and (P08, FL grids)
processed windows of D8 UAV-SEAD, D4 ALFA, D3 Mendeley, D10 UAV-NIDD (CC BY 4.0) and D9 RflyMAD (non-commercial
academic use; derived windows only, private dataset used solely for our own computation; logged in DATASHEET/log).
A BUNDLE_MANIFEST.json (git sha + sha256 per file) is placed inside the zip.

    python tools/make_kaggle_bundle.py [--user KAGGLE_USER]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "bundle"
INCLUDE = ["src", "requirements-lock.txt", "tools/__init__.py", "tools/env_fingerprint.py",
           "data/processed/px4sih/windows.csv.gz", "data/processed/px4sih/splits.json", "data/processed/px4sih/flights.csv",
           "data/processed/uav_attack/windows.csv.gz", "data/processed/uav_attack/splits.json", "data/processed/uav_attack/flights.csv",
           *[f"data/processed/{d}/{f}" for d in ("uav_sead", "rflymad", "alfa", "mendeley", "uav_nidd")
             for f in ("windows.csv.gz", "splits.json", "flights.csv")],
           "data/synthetic/telemetry.csv", "data/synthetic/telemetry.meta.json",
           "results/v2/raw/e2_rap/records.jsonl", "results/v2/raw/e2_rap/registry.json", "results/v2/raw/e2_rap/build_info.json",
           "results/v2/raw/e2_rap/cas", "results/v2/raw/x11/x11_px4sih.jsonl",
           "results/v2/raw/x17/built_laptop"]                    # X17: the laptop-built tree-model records
SKIP = ("node_modules", "__pycache__", ".pytest_cache", "fabric_caliper", "fabric-samples")


def files():
    for inc in INCLUDE:
        p = ROOT / inc
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not any(s in f.parts for s in SKIP):
                    yield f
        elif p.exists():
            yield p
        else:
            raise FileNotFoundError(inc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", default="<KAGGLE_USER>")
    a = ap.parse_args(argv)
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("xai-trust-code-*.zip"):
        old.unlink()
    zpath = OUT / f"xai-trust-code-{sha}.zip"
    manifest = {"git_sha": sha, "dirty": bool(dirty), "files": {}}
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files():
            rel = f.relative_to(ROOT).as_posix()
            manifest["files"][rel] = hashlib.sha256(f.read_bytes()).hexdigest()
            z.write(f, rel)
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True))
    (OUT / "dataset-metadata.json").write_text(json.dumps({"title": "xai-trust-code", "id": f"{a.user}/xai-trust-code",
                                                           "licenses": [{"name": "other"}]}, indent=2) + "\n")
    print(f"{zpath.relative_to(ROOT)}: {len(manifest['files'])} files, {zpath.stat().st_size / 1e6:.1f} MB, sha {sha}{' (DIRTY tree)' if dirty else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

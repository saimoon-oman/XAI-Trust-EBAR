"""Build or verify data/MANIFEST.sha256 (P03.6; `make verify-data`).

Covers data/processed/** and data/raw/px4sih/** (as P03.6 specifies) plus the other raw datasets used
in v2, so any byte change in the frozen data fails verification. Lines: "<sha256>  <path relative to repo>".

    python tools/data_manifest.py --write     # freeze (CP2)
    python tools/data_manifest.py --verify    # exit 1 on any missing, changed or extra file
    python tools/data_manifest.py --verify --present-only   # public checkout: absent files are reported, not failed
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "MANIFEST.sha256"
ROOTS = ("data/processed", "data/raw/px4sih", "data/raw/uav_attack", "data/raw/alfa", "data/raw/uav_sead",
         "data/raw/rflymad", "data/raw/uav_nidd", "data/raw/gps_spoofing_mendeley")
SKIP_SUFFIXES = (".part", ".tmp")


def files() -> list[Path]:
    out = []
    for r in ROOTS:
        base = ROOT / r
        if base.exists():
            out += [p for p in base.rglob("*") if p.is_file() and not p.name.endswith(SKIP_SUFFIXES)]
    return sorted(out)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write() -> int:
    lines = [f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in files()]
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}: {len(lines)} files")
    return 0


def verify(present_only: bool = False) -> int:
    if not MANIFEST.exists():
        print("data/MANIFEST.sha256 missing: run with --write at the data freeze (CP2)")
        return 1
    expected = {}
    for line in MANIFEST.read_text().splitlines():
        h, rel = line.split("  ", 1)
        expected[rel] = h
    present = {p.relative_to(ROOT).as_posix(): p for p in files()}
    missing = sorted(set(expected) - set(present))
    extra = sorted(set(present) - set(expected))
    changed = sorted(rel for rel in set(expected) & set(present) if sha256(present[rel]) != expected[rel])
    for name, lst in (("MISSING", missing), ("CHANGED", changed), ("EXTRA", extra)):
        for rel in lst[:20]:
            print(f"{name}: {rel}")
    if present_only:
        ok = not (changed or extra)
        print(f"verify-data (present only): {'OK' if ok else 'FAIL'} ({len(expected) - len(missing)} of {len(expected)} "
              f"files checked; not present {len(missing)}, changed {len(changed)}, extra {len(extra)})")
        return 0 if ok else 1
    ok = not (missing or changed or extra)
    print(f"verify-data: {'OK' if ok else 'FAIL'} ({len(expected)} files; missing {len(missing)}, changed {len(changed)}, extra {len(extra)})")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--present-only", action="store_true", help="with --verify: report absent files instead of failing")
    a = ap.parse_args(argv)
    return write() if a.write else verify(present_only=a.present_only)


if __name__ == "__main__":
    sys.exit(main())

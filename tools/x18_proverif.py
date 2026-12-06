"""X18: write the three ProVerif variants from verification/ebar.pv.in and run them in the xai-proverif container.

    python tools/x18_proverif.py            # -> verification/ebar_{main,v1seed,noreadset}.pv, results/v2/raw/x18/*.txt,
                                            #    results/v2/tables/x18_proverif.csv (variant, query, result)
main      : seed rule v2, Fabric read-set check on the device key (the design)
v1seed    : first seed rule (cfgId, uavId, counter); everything else as main
noreadset : the committer does not re-check what the endorser read for the device key
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "verification"
RAW = ROOT / "results" / "v2" / "raw" / "x18"
TABLE = ROOT / "results" / "v2" / "tables" / "x18_proverif.csv"
IMAGE = "xai-proverif:2"

COMMIT = "event CommittedRec(uav, ctr, hw, mid, cid, hp); insert ledger(uav, ctr, hw, mid, cid, hp)"
WITH_RS = f"""get devices(=uav, pkcur) in
        (if rd = pkcur then {COMMIT}; event CommittedEnrolled(uav, ctr, hw))
      else
        (if rd = nodev then {COMMIT}) )"""
NO_RS = f"""{COMMIT};
        get devices(=uav, pkd) in event CommittedEnrolled(uav, ctr, hw) )"""
OLD_BLOCK = """@READSET@
        event CommittedRec(uav, ctr, hw, mid, cid, hp);
        insert ledger(uav, ctr, hw, mid, cid, hp);
        get devices(=uav, pkd) in event CommittedEnrolled(uav, ctr, hw) )"""
VARIANTS = {"main": ("seedv2(cid)", WITH_RS), "v1seed": ("seedv1(cid, uav, ctr)", WITH_RS), "noreadset": ("seedv2(cid)", NO_RS)}


def main() -> None:
    tpl = (V / "ebar.pv.in").read_text()
    assert tpl.count(OLD_BLOCK) == 1
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (seed, rs) in VARIANTS.items():
        src = tpl.replace(OLD_BLOCK, rs).replace("@SEED@", seed)
        (V / f"ebar_{name}.pv").write_text(src)
        r = subprocess.run(["docker", "run", "--rm", "-v", f"{V}:/w:ro", IMAGE, f"/w/ebar_{name}.pv"],
                           capture_output=True, text=True, timeout=3600)
        out = r.stdout + r.stderr
        (RAW / f"ebar_{name}.txt").write_text(out)
        for k, m in enumerate(re.finditer(r"^RESULT (.*) is (true|false|cannot be proved)\.?$", out, re.M), start=1):
            rows.append(f"{name},{k},\"{m.group(1).strip()}\",{m.group(2)}")
        print(name, "rc", r.returncode, [l for l in out.splitlines() if l.startswith("RESULT")][:9] or out[-600:])
    TABLE.write_text("variant,query_no,query,result\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

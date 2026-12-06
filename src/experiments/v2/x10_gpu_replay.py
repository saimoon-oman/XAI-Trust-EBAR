"""X10 (exploratory, docs/preregistration.md "X9-X12"): does replay stay bit-exact on a GPU?

    python -m experiments.v2.x10_gpu_replay --setting cuda64 [--limit N] --out DIR
settings: cpu64 (PyTorch CPU float64), cuda64, cuda32, cuda64_det (float64, TF32 off, deterministic algorithms on).

Input: the E2 record set (results/v2/raw/e2_rap: records.jsonl, registry.json, cas/). For each record, p_q and phi are
recomputed with audit.torch_replay.TorchScoringModel and compared with the recorded values (RAP's equality test), and
with the NumPy reference before quantisation. Writes x10_<setting>.json (summary) and x10_<setting>.jsonl (per record).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from audit.canon import dequantise
from audit.cas import CAS
from audit import ebar
from audit.model_io import ScoringModel
from audit.torch_replay import TorchScoringModel, compare_record

ROOT = Path(__file__).resolve().parents[3]
E2 = ROOT / "results" / "v2" / "raw" / "e2_rap"
SETTINGS = {"cpu64": ("cpu", "float64", False), "cuda64": ("cuda", "float64", False),
            "cuda32": ("cuda", "float32", False), "cuda64_det": ("cuda", "float64", True)}


def run(setting: str, out: Path, limit: int | None = None) -> dict:
    device, dtype, det = SETTINGS[setting]
    import torch
    if det:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    cas = CAS(E2 / "cas")
    reg = json.loads((E2 / "registry.json").read_text())
    recs = [json.loads(l) for l in (E2 / "records.jsonl").read_text().splitlines() if l.strip()][:limit]
    models, rows, t0 = {}, [], time.perf_counter()
    for r in recs:
        mid = r["modelId"]
        if mid not in models:
            theta = cas.get_tagged(mid, "theta")
            models[mid] = (ScoringModel.from_theta(theta), TorchScoringModel.from_theta(theta, device=device, dtype=dtype))
        ref, tm = models[mid]
        cfg = reg["cfgs"][r["cfgId"]]
        x = dequantise(cas.get_tagged(r["hWin"], "win"))
        bg = dequantise(cas.get_tagged(r["hBg"], "bg"))
        phi_obj = cas.get_tagged(r["hPhi"], "phi")
        c = compare_record(tm, ref, x, bg, cfg, ebar.derive_seed(r["cfgId"], r["uavId"], r["ctr"]), r["p_q"], phi_obj)
        rows.append(dict(c, uavId=r["uavId"], ctr=r["ctr"]))
    accept = [x["p_match"] and x["phi_match"] for x in rows]
    s = {"setting": setting, "device": device, "dtype": dtype, "deterministic": det, "n": len(rows),
         "accept": int(sum(accept)), "p_match": int(sum(x["p_match"] for x in rows)),
         "phi_match": int(sum(x["phi_match"] for x in rows)),
         "p_dev_max": max(x["p_dev"] for x in rows), "phi_dev_max": max(x["phi_dev"] for x in rows),
         "seconds": round(time.perf_counter() - t0, 1), "torch": torch.__version__,
         "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
         "cuda": torch.version.cuda if device == "cuda" else None}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"x10_{setting}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / f"x10_{setting}.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s), flush=True)
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--setting", choices=list(SETTINGS), required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "v2" / "raw" / "x10")
    a = ap.parse_args(argv)
    run(a.setting, a.out, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

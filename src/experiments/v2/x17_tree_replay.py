"""X17 (exploratory, docs/preregistration.md "X15-X19"): replay with a gradient-boosted tree detector.

    python -m experiments.v2.x17_tree_replay build                                  # fit, register, 1,000 records
    python -m experiments.v2.x17_tree_replay replay --dir D --env venv [--compare-to D2] [--summary-out F]
    python -m experiments.v2.x17_tree_replay rebuild --into D                       # same records rebuilt elsewhere

Model: scikit-learn HistGradientBoostingClassifier with the X11 hyperparameters of D2 seed 0 (results/v2/raw/x11),
refit once centrally on the D2 training split (raw float64 features, NaN handled by the trees; windows with an unknown
label dropped; columns that are all NaN in training are set to 0 for fitting only, as a constant column is never split), iteration count chosen as in X11 on the seed-0 validation flights. Registered with aggId "central".
Records: the 1,000 E2 windows (same uavId, ctr, tsClient), the E2 background, M = 32, the new seed rule.
Output: results/v2/raw/x17/built_laptop/{records.jsonl, registry.json, build_info.json, cas/}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from audit import ebar
from audit.canon import canon_array, dequantise
from audit.cas import CAS
from audit.model_io import TreeScoringModel, model_from_theta
from audit.rap import replay
from chain.mock_ledger_v2 import MockLedgerV2, RegistryView

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "v2" / "raw" / "x17"
BUILT = RAW / "built_laptop"
E2 = ROOT / "results" / "v2" / "raw" / "e2_rap"
X11 = ROOT / "results" / "v2" / "raw" / "x11" / "x11_px4sih.jsonl"
E = {"Org1MSP", "Org2MSP"}


def x11_hp() -> dict:
    rows = [json.loads(l) for l in X11.read_text().splitlines() if l.strip()]
    (r,) = [r for r in rows if r["model"] == "hgb" and r["seed"] == 0]
    return r["hp"]


def fit():
    from experiments.v2.e2_rap_local import load_d2
    from experiments.v2.x11_detector import hgb_fit, split
    w, splits, _, feats = load_d2()
    tr = w[w.flight_id.isin(splits["train"]) & (w.label >= 0)]
    te = w[w.flight_id.isin(splits["test"]) & (w.label >= 0)]
    X, y = tr[feats].to_numpy(np.float64), tr["label"].to_numpy().astype(int)
    all_nan = np.all(np.isnan(X), axis=0)       # sklearn cannot bin an all-NaN column; a constant column is never split
    X[:, all_nan] = 0.0
    a, v = split(tr.flight_id.to_numpy(), 0)
    m, val_ap = hgb_fit(x11_hp(), X[a], y[a], X[v], y[v], 0)
    p = m.predict_proba(te[feats].to_numpy(np.float64))[:, 1]
    yt = te["label"].to_numpy().astype(int)
    yh = (p >= 0.5).astype(int)
    tp, fp, fn = int(((yh == 1) & (yt == 1)).sum()), int(((yh == 1) & (yt == 0)).sum()), int(((yh == 0) & (yt == 1)).sum())
    info = {"val_ap": float(val_ap), "n_iter": int(m.n_iter_), "test_f1_05": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "n_train": int(len(tr)), "n_features": len(feats), "n_all_nan_train_columns": int(all_nan.sum()), "hp": x11_hp(),
            "train_digest": hashlib.sha256(json.dumps(sorted(splits["train"])).encode()).hexdigest()}
    return m, info


def build() -> dict:
    t0 = time.perf_counter()
    m, info = fit()
    tm = TreeScoringModel.from_sklearn(m)
    src = CAS(E2 / "cas")
    reg_e2 = json.loads((E2 / "registry.json").read_text())
    (_, cfg1), = reg_e2["cfgs"].items()
    BUILT.mkdir(parents=True, exist_ok=True)
    cas = CAS(BUILT / "cas")
    mid = cas.put_tagged("theta", tm.theta_obj())
    model = model_from_theta(cas.get_tagged(mid, "theta"))
    bgobj = src.get_tagged(cfg1["hBg"], "bg")
    cas.put_tagged("bg", bgobj)
    bg = dequantise(bgobj)
    cfg = ebar.explainer_config(M=cfg1["M"], h_bg=cfg1["hBg"], lib_hash=cfg1["libHash"], valid_from_ms=cfg1["validFrom"],
                                valid_to_ms=cfg1["validTo"], seed_rule=ebar.SEED_RULE_V2)
    led = MockLedgerV2()
    cid = led.register_explainer_config(cfg, "Org2MSP")
    led.register_model(ebar.model_registry_entry(mid, 1, "central", [info["train_digest"]], [0.0], None), E)
    recs = []
    for r in (json.loads(l) for l in (E2 / "records.jsonl").read_text().splitlines()):
        rec = ebar.build_record(cas, uav_id=r["uavId"], ctr=r["ctr"], ts_client_ms=r["tsClient"],
                                window=dequantise(src.get_tagged(r["hWin"], "win")), model=model, model_id=mid,
                                rnd=1, agg_id="central", cfg=cfg, cfg_id=cid, bg=bg)
        led.record_decision(rec, rec["tsClient"] + 200, E)
        recs.append(rec)
    (BUILT / "records.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    v = led.view()
    (BUILT / "registry.json").write_text(json.dumps({"models": v.models, "cfgs": v.cfgs}, sort_keys=True, indent=1) + "\n")
    info.update({"model_id": mid, "cfg_id": cid, "n_records": len(recs), "n_trees": len(tm.trees),
                 "n_nodes": int(sum(len(t["leaf"]) for t in tm.trees)), "python": platform.python_version(),
                 "seconds": round(time.perf_counter() - t0, 1),
                 "mean_p": float(np.mean([r["p_q"] for r in recs])) / 1e6})
    (BUILT / "build_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))
    return info


def rebuild(into: Path) -> None:
    src = CAS(BUILT / "cas")
    reg = json.loads((BUILT / "registry.json").read_text())
    (mid, entry), = reg["models"].items()
    (cid, cfg), = reg["cfgs"].items()
    dst = CAS(into / "cas")
    theta, bgobj = src.get_tagged(mid, "theta"), src.get_tagged(cfg["hBg"], "bg")
    dst.put_tagged("theta", theta)
    dst.put_tagged("bg", bgobj)
    model, bg = model_from_theta(theta), dequantise(bgobj)
    recs = [ebar.build_record(dst, uav_id=r["uavId"], ctr=r["ctr"], ts_client_ms=r["tsClient"],
                              window=dequantise(src.get_tagged(r["hWin"], "win")), model=model, model_id=mid,
                              rnd=entry["round"], agg_id=entry["aggId"], cfg=cfg, cfg_id=cid, bg=bg)
            for r in (json.loads(l) for l in (BUILT / "records.jsonl").read_text().splitlines())]
    (into / "records.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    (into / "registry.json").write_text((BUILT / "registry.json").read_text())
    print(f"rebuilt {len(recs)} records into {into}")


def replay_dir(d: Path, env: str, compare_to: Path | None = None) -> dict:
    cas = CAS(d / "cas")
    reg = json.loads((d / "registry.json").read_text())
    view = RegistryView(models=reg["models"], cfgs=reg["cfgs"])
    recs = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]
    kinds, ms = [], []
    for r in recs:
        t0 = time.perf_counter()
        kinds.append(replay(r, view, cas).kind)
        ms.append((time.perf_counter() - t0) * 1000)
    s = pd.Series(kinds)
    out = {"env": env, "n": len(recs), "bit_exact": int((s == "ACCEPT").sum()), "nondet": int((s == "NONDETERMINISM").sum()),
           "tamper": int((s == "TAMPER").sum()), "other": int((~s.isin(["ACCEPT", "NONDETERMINISM", "TAMPER"])).sum()),
           "mean_ms": round(float(np.mean(ms)), 3), "p95_ms": round(float(np.percentile(ms, 95)), 3),
           "python": platform.python_version()}
    if compare_to is not None:
        other = {(r["uavId"], r["ctr"]): r["casPtr"] for r in
                 (json.loads(l) for l in (compare_to / "records.jsonl").read_text().splitlines())}
        out["identical_records"] = int(sum(other.get((r["uavId"], r["ctr"])) == r["casPtr"] for r in recs))
    print(json.dumps(out))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["build", "replay", "rebuild"])
    ap.add_argument("--dir", type=Path, default=BUILT)
    ap.add_argument("--into", type=Path)
    ap.add_argument("--env", default="venv")
    ap.add_argument("--compare-to", type=Path)
    ap.add_argument("--summary-out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build()
    elif a.cmd == "rebuild":
        rebuild(a.into)
    else:
        res = replay_dir(a.dir, a.env, a.compare_to)
        if a.summary_out:
            a.summary_out.parent.mkdir(parents=True, exist_ok=True)
            a.summary_out.write_text(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

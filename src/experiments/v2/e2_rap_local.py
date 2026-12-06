"""E2 (local half, P04.7): RAP bit-exactness on 1,000 EBAR records built from D2 test windows.

    python -m experiments.v2.e2_rap_local --build                 # train K=15 FedAvg (seed 0), build records
    python -m experiments.v2.e2_rap_local --replay --env venv     # fresh process, replay all records
    docker run --rm --user $(id -u):$(id -g) -v "$PWD":/work xai-trust-ml:v2 \
        python -m experiments.v2.e2_rap_local --replay --env docker

Outputs: results/v2/raw/e2_rap/{records.jsonl, registry.json, build_info.json, replay_<env>.jsonl, cas/}
         results/v2/tables/e2_rap_local.csv  (env, n, bit_exact, nondet, tamper, mean_ms, p95_ms)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from audit import ebar
from data.common import windows_path
from audit.cas import CAS
from audit.canon import canon_array
from audit.model_io import ScoringModel
from audit.rap import replay
from chain.mock_ledger_v2 import MockLedgerV2, RegistryView
from fl.client import FLClient
from fl.orchestrator import FLOrchestrator

ROOT = Path(__file__).resolve().parents[3]
D2 = ROOT / "data" / "processed" / "px4sih"
OUT = ROOT / "results" / "v2" / "raw" / "e2_rap"
TABLE = ROOT / "results" / "v2" / "tables" / "e2_rap_local.csv"
META = ("flight_id", "t_start", "t_end", "label", "onset")
SEED, K, ROUNDS, N_RECORDS, M, N_BG = 0, 15, 20, 1000, 32, 32
T_BASE_MS = 1_780_000_000_000


def lib_hash() -> str:
    return hashlib.sha256((ROOT / "requirements-lock.txt").read_bytes()).hexdigest()


def load_d2():
    w = pd.read_csv(windows_path("px4sih"))
    splits = json.loads((D2 / "splits.json").read_text())
    flights = pd.read_csv(D2 / "flights.csv")
    feats = [c for c in w.columns if c not in META]
    return w, splits, flights, feats


def standardiser(X: np.ndarray):
    """Training statistics for the explicit imputation folded into θ (all-NaN column -> mean 0, std 1)."""
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m, s = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.where(np.isfinite(s) & (s >= 1e-8), s, 1.0)
    return m, s


def build() -> None:
    w, splits, flights, feats = load_d2()
    rng = np.random.Generator(np.random.PCG64(SEED))
    tr = w[w.flight_id.isin(splits["train"])]
    m, s = standardiser(tr[feats].to_numpy(np.float64))

    def z(X):
        Z = (X - m) / s
        return np.where(np.isnan(Z), 0.0, Z)

    # K = 15 clients: each depot's training flights split into 3 groups (flight-level, seeded)
    dep = flights.set_index("flight_id")["depot"]
    clients = []
    for d in sorted(dep.unique()):
        ids = np.array(sorted(f for f in splits["train"] if dep[f] == d))
        rng.shuffle(ids)
        for g in np.array_split(ids, 3):
            part = tr[tr.flight_id.isin(g)]
            clients.append(FLClient(len(clients), z(part[feats].to_numpy(np.float64)), part["label"].to_numpy(),
                                    input_dim=len(feats), seed=SEED))
    assert len(clients) == K
    orch = FLOrchestrator(clients, input_dim=len(feats), aggregator="fedavg", seed=SEED)
    orch.scaler_mean, orch.scaler_std = np.zeros(len(feats)), np.ones(len(feats))  # inputs are already standardised
    orch.global_model.set_scaler(orch.scaler_mean, orch.scaler_std)
    orch.run(rounds=ROUNDS, local_epochs=1, lr=1e-3, batch_size=64)
    model = ScoringModel.from_mlp(orch.global_model, mean=m, std=s)

    OUT.mkdir(parents=True, exist_ok=True)
    cas = CAS(OUT / "cas")
    ledger = MockLedgerV2()
    theta_id = cas.put_tagged("theta", model.theta_obj())
    bg = tr[feats].to_numpy(np.float64)[rng.choice(len(tr), size=N_BG, replace=False)]
    h_bg = cas.put_tagged("bg", canon_array(bg))
    cfg = ebar.explainer_config(M=M, h_bg=h_bg, lib_hash=lib_hash(), valid_from_ms=T_BASE_MS - 10**8, valid_to_ms=T_BASE_MS + 10**10)
    cfg_id = ledger.register_explainer_config(cfg, creator_msp="Org2MSP")
    upd = [ebar.htag("upd", ScoringModel.from_mlp(c.model, m, s).theta_obj()) for c in clients]
    ledger.register_model(ebar.model_registry_entry(theta_id, rnd=ROUNDS, agg_id="fedavg", update_digests=upd,
                                                    anomaly_scores=[0.0] * K, prev_model_id=None), endorsers={"Org1MSP", "Org3MSP"})
    model = ScoringModel.from_theta(cas.get_tagged(theta_id, "theta"))

    te = w[w.flight_id.isin(splits["test"]) & (w.label >= 0)]
    pick = te.iloc[np.sort(rng.choice(len(te), size=N_RECORDS, replace=False))].sort_values(["flight_id", "t_start"])
    records, ctr = [], {}
    for _, row in pick.iterrows():
        uav = row["flight_id"]
        ctr[uav] = ctr.get(uav, 0) + 1
        ts = T_BASE_MS + int(row["t_start"] * 1000)
        rec = ebar.build_record(cas, uav_id=uav, ctr=ctr[uav], ts_client_ms=ts, window=row[feats].to_numpy(np.float64),
                                model=model, model_id=theta_id, rnd=ROUNDS, agg_id="fedavg", cfg=cfg, cfg_id=cfg_id, bg=bg)
        ledger.record_decision(rec, tx_ts_ms=ts + 200, endorsers={"Org1MSP", "Org2MSP"})
        records.append(rec)
    (OUT / "records.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    view = ledger.view()
    (OUT / "registry.json").write_text(json.dumps({"models": view.models, "cfgs": view.cfgs}, sort_keys=True, indent=1) + "\n")
    (OUT / "build_info.json").write_text(json.dumps({
        "seed": SEED, "K": K, "rounds": ROUNDS, "aggregator": "fedavg", "n_records": len(records), "M": M, "n_bg": N_BG,
        "n_features": len(feats), "model_id": theta_id, "cfg_id": cfg_id, "lib_hash": cfg["libHash"],
        "d2_manifest_note": "data-freeze-v1", "python": platform.python_version()}, indent=1) + "\n")
    print(f"built {len(records)} records over {len(ctr)} UAVs; model {theta_id[:12]}… cfg {cfg_id[:12]}…")


def replay_all(env: str) -> dict:
    cas = CAS(OUT / "cas")
    reg = json.loads((OUT / "registry.json").read_text())
    view = RegistryView(models=reg["models"], cfgs=reg["cfgs"])
    records = [json.loads(l) for l in (OUT / "records.jsonl").read_text().splitlines()]
    rows, times = [], []
    for r in records:
        t0 = time.perf_counter()
        v = replay(r, view, cas)
        dt = (time.perf_counter() - t0) * 1000
        times.append(dt)
        rows.append({"uavId": r["uavId"], "ctr": r["ctr"], "kind": v.kind, "field": v.field, "ms": round(dt, 3)})
    (OUT / f"replay_{env}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    kinds = pd.Series([x["kind"] for x in rows])
    summary = {"env": env, "n": len(rows), "bit_exact": int((kinds == "ACCEPT").sum()),
               "nondet": int((kinds == "NONDETERMINISM").sum()), "tamper": int((kinds == "TAMPER").sum()),
               "mean_ms": round(float(np.mean(times)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3)}
    other = int(len(rows) - summary["bit_exact"] - summary["nondet"] - summary["tamper"])
    if other:
        summary["note"] = f"{other} other verdicts: {kinds.value_counts().to_dict()}"
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(TABLE) if TABLE.exists() else pd.DataFrame()
    if len(existing):
        existing = existing[existing.env != env]
    cols = ["env", "n", "bit_exact", "nondet", "tamper", "mean_ms", "p95_ms"]
    out = pd.concat([existing, pd.DataFrame([{k: summary[k] for k in cols}])], ignore_index=True)[cols]
    out.to_csv(TABLE, index=False)
    sys.path.insert(0, str(ROOT))
    from tools.env_fingerprint import fingerprint
    (OUT / f"env_{env}.json").write_text(json.dumps(fingerprint(), indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps(summary))
    return summary


def rebuild(out_dir: Path) -> None:
    """Cross-environment half (P06.4): rebuild the SAME records (same windows, uavId, ctr, tsClient) from the
    registered model and config in the shipped CAS into out_dir; the other environment replays them and
    compares record hashes one-to-one with the original set."""
    src_cas = CAS(OUT / "cas")
    reg = json.loads((OUT / "registry.json").read_text())
    (model_id, entry), = reg["models"].items()
    (cfg_id, cfg), = reg["cfgs"].items()
    dst = CAS(out_dir / "cas")
    theta = src_cas.get_tagged(model_id, "theta")
    bgobj = src_cas.get_tagged(cfg["hBg"], "bg")
    dst.put_tagged("theta", theta)
    dst.put_tagged("bg", bgobj)
    model = ScoringModel.from_theta(theta)
    from audit.canon import dequantise
    bg = dequantise(bgobj)
    recs = []
    for r in (json.loads(l) for l in (OUT / "records.jsonl").read_text().splitlines()):
        window = dequantise(src_cas.get_tagged(r["hWin"], "win"))
        recs.append(ebar.build_record(dst, uav_id=r["uavId"], ctr=r["ctr"], ts_client_ms=r["tsClient"], window=window, model=model,
                                      model_id=model_id, rnd=entry["round"], agg_id=entry["aggId"], cfg=cfg, cfg_id=cfg_id, bg=bg))
    (out_dir / "records.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    (out_dir / "registry.json").write_text((OUT / "registry.json").read_text())
    print(f"rebuilt {len(recs)} records into {out_dir}")


def replay_dir(record_dir: Path, env: str, compare_to: Path | None = None) -> dict:
    """Replay a record set stored in record_dir (records.jsonl, registry.json, cas/); optionally count records
    identical (same casPtr, hPhi, p_q) to the set in compare_to."""
    cas = CAS(record_dir / "cas")
    reg = json.loads((record_dir / "registry.json").read_text())
    view = RegistryView(models=reg["models"], cfgs=reg["cfgs"])
    records = [json.loads(l) for l in (record_dir / "records.jsonl").read_text().splitlines()]
    kinds, times = [], []
    for r in records:
        t0 = time.perf_counter()
        kinds.append(replay(r, view, cas).kind)
        times.append((time.perf_counter() - t0) * 1000)
    s = pd.Series(kinds)
    out = {"env": env, "n": len(records), "bit_exact": int((s == "ACCEPT").sum()), "nondet": int((s == "NONDETERMINISM").sum()),
           "tamper": int((s == "TAMPER").sum()), "mean_ms": round(float(np.mean(times)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3)}
    if compare_to is not None:
        other = {(r["uavId"], r["ctr"]): r for r in (json.loads(l) for l in (compare_to / "records.jsonl").read_text().splitlines())}
        same = [other.get((r["uavId"], r["ctr"]), {}).get("casPtr") == r["casPtr"] for r in records]
        out["identical_records"] = int(sum(same))
    print(json.dumps(out))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--env", default="venv")
    ap.add_argument("--rebuild-into", type=Path)
    ap.add_argument("--replay-dir", type=Path)
    ap.add_argument("--compare-to", type=Path)
    ap.add_argument("--summary-out", type=Path)
    a = ap.parse_args(argv)
    if a.rebuild_into:
        rebuild(a.rebuild_into)
    if a.replay_dir:
        res = replay_dir(a.replay_dir, a.env, a.compare_to)
        if a.summary_out:
            a.summary_out.parent.mkdir(parents=True, exist_ok=True)
            a.summary_out.write_text(json.dumps(res) + "\n")
    if a.build:
        build()
    if a.replay:
        replay_all(a.env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

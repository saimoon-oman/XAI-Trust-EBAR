"""X5 (exploratory, post-CP5): end-to-end cost of one audited decision on the live Fabric network.

    make fabric-up-raft4 (or bft) && python -m experiments.v2.x5_pipeline --consensus raft4

1,000 sequential decisions (closed loop, one in flight), windows and (uavId, ctr) taken from the E2 record set.
Per decision, in order:
  edge     score_ms    model.predict_p on the canonical window
           explain_ms  deterministic explainer (the approved config)
           build_ms    ebar.build_record end to end (re-does score + explain, then hashing + CAS writes)
  ledger   submit_ms, commit_ms, total_ms from the gateway client (endorse + order + commit)
  auditor  read_ms (history of the UAV from the ledger, once per UAV) and rap_ms (replay of one record)
Score and explain are timed separately on the same inputs, so hash_cas_ms = build_ms - score_ms - explain_ms.
Outputs: results/v2/ledger/x5/<consensus>/{decisions.jsonl, rap.jsonl, summary.json, env.json}
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from audit import ebar
from audit.canon import canon_array, dequantise
from audit.cas import CAS
from audit.model_io import ScoringModel
from audit.rap import replay

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "chain" / "fabric_v2" / "probe"))
from client import FabricEbar  # noqa: E402

E2 = ROOT / "results" / "v2" / "raw" / "e2_rap"


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 2) if len(xs) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--consensus", required=True, choices=["raft4", "bft"])
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args(argv)
    out = ROOT / "results" / "v2" / "ledger" / "x5" / a.consensus
    out.mkdir(parents=True, exist_ok=True)
    e2cas = CAS(E2 / "cas")
    cas = CAS(out / "cas")
    reg = json.loads((E2 / "registry.json").read_text())
    (model_id, entry), = reg["models"].items()
    (_, cfg_e2), = reg["cfgs"].items()
    for d, tag in ((model_id, "theta"), (cfg_e2["hBg"], "bg")):
        cas.put_tagged(tag, e2cas.get_tagged(d, tag))
    model = ScoringModel.from_theta(cas.get_tagged(model_id, "theta"))
    bg = dequantise(cas.get_tagged(cfg_e2["hBg"], "bg"))
    now = int(time.time() * 1000)
    cfg = ebar.explainer_config(M=cfg_e2["M"], h_bg=cfg_e2["hBg"], lib_hash=cfg_e2["libHash"],
                                valid_from_ms=now - 3_600_000, valid_to_ms=now + 30 * 86_400_000)
    e2recs = [json.loads(l) for l in (E2 / "records.jsonl").read_text().splitlines()][:a.n]
    rows, raps = [], []
    t_start = time.time()
    with FabricEbar() as fab:
        r = fab.register_cfg(cfg); assert r["ok"], r
        cfg_id = r["result"]
        r = fab.register_model({k: v for k, v in entry.items() if k != "active"})
        assert r["ok"] or r.get("code") == "DUPLICATE", r   # X13: the same model may already be registered (setup_registry)
        bg_c = dequantise(canon_array(bg))
        for e in e2recs:
            window = dequantise(e2cas.get_tagged(e["hWin"], "win"))
            w_c = dequantise(canon_array(window))
            t = time.perf_counter(); model.predict_p(w_c[None, :]); score_ms = ms(t)
            t = time.perf_counter(); ebar.explain(model, w_c, bg_c, cfg, ebar.derive_seed(cfg_id, e["uavId"], e["ctr"])); explain_ms = ms(t)
            t = time.perf_counter()
            rec = ebar.build_record(cas, uav_id=e["uavId"], ctr=e["ctr"], ts_client_ms=int(time.time() * 1000), window=window,
                                    model=model, model_id=model_id, rnd=entry["round"], agg_id=entry["aggId"],
                                    cfg=cfg, cfg_id=cfg_id, bg=bg)
            build_ms = ms(t)
            res = fab.record(rec)
            rows.append({"uavId": rec["uavId"], "ctr": rec["ctr"], "score_ms": score_ms, "explain_ms": explain_ms,
                         "build_ms": build_ms, "hash_cas_ms": build_ms - score_ms - explain_ms,
                         **{k: res.get(k) for k in ("ok", "code", "submit_ms", "commit_ms", "total_ms")}})
        view = fab.registry_view([model_id], [cfg_id])
        for u in sorted({x["uavId"] for x in rows if x["ok"]}):
            t = time.perf_counter(); hist = fab.history(u); read_ms = ms(t)
            for rec in hist:
                t = time.perf_counter(); v = replay(rec, view, cas)
                raps.append({"uavId": u, "ctr": rec["ctr"], "kind": v.kind, "rap_ms": ms(t), "read_ms_uav": read_ms, "n_uav": len(hist)})
    ok = [x for x in rows if x["ok"]]
    def stat(key, src=ok):
        xs = [x[key] for x in src if x.get(key) is not None]
        return {"mean": round(float(np.mean(xs)), 2) if xs else None, "p50": pct(xs, 50), "p95": pct(xs, 95), "p99": pct(xs, 99)}
    summary = {"consensus": a.consensus, "n": len(rows), "committed": len(ok),
               "fail_codes": {c: sum(x["code"] == c for x in rows if not x["ok"]) for c in {x["code"] for x in rows if not x["ok"]}},
               "rap_accept": f"{sum(r['kind'] == 'ACCEPT' for r in raps)}/{len(raps)}",
               "edge": {k: stat(k) for k in ("score_ms", "explain_ms", "hash_cas_ms", "build_ms")},
               "ledger": {k: stat(k) for k in ("submit_ms", "commit_ms", "total_ms")},
               "auditor": {"rap_ms": stat("rap_ms", raps),
                           "read_ms_per_record": stat("r", [{"r": r["read_ms_uav"] / r["n_uav"]} for r in raps])},
               "wall_s": round(time.time() - t_start, 1)}
    e2e = [x["build_ms"] + x["total_ms"] for x in ok]
    summary["edge_plus_ledger_ms"] = {"p50": pct(e2e, 50), "p95": pct(e2e, 95), "p99": pct(e2e, 99), "max": pct(e2e, 100)}
    (out / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "rap.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raps))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "env.json").write_text(json.dumps({"python": platform.python_version(), "machine": platform.machine(),
                                              "processor": platform.processor()}) + "\n")
    print(json.dumps(summary, indent=1))
    return 0 if summary["committed"] == summary["n"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

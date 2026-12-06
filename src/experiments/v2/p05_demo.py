"""P05.6 end-to-end demo on the live Fabric 3.1 network (run once per consensus: raft, bft).

    make fabric-up-raft && python -m experiments.v2.p05_demo --consensus raft

Steps: register 1 explainer config (Org2) + 1 model (Org1); record 100 decisions (Org1); RAP against the
ledger for all 100; negative checks: tampered CAS object -> TAMPER, unregistered cfgId -> chaincode
reject, skipped counter -> reject, RegisterExplainerConfig from Org1 -> reject. Memory peak via docker stats.
Outputs: results/v2/ledger/demo/<consensus>/{summary.json, latencies.jsonl, verdicts.jsonl, docker_stats.csv, env.json}
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from audit import ebar
from audit.canon import dequantise
from audit.cas import CAS
from audit.model_io import ScoringModel
from audit.rap import replay

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "chain" / "fabric_v2" / "probe"))
from client import FabricEbar  # noqa: E402

E2 = ROOT / "results" / "v2" / "raw" / "e2_rap"
N = 100


class MemSampler(threading.Thread):
    """Samples docker stats every ~2 s; keeps per-container and total peaks (MiB) of Fabric containers."""
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.stop = [], threading.Event()

    @staticmethod
    def _mib(s):
        v, unit = re.match(r"([\d.]+)\s*([KMG]i?B)", s).groups()
        return float(v) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "KB": 1 / 1000, "MB": 1, "GB": 1000}.get(unit, 1)

    def run(self):
        while not self.stop.is_set():
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.MemUsage}}"],
                                 capture_output=True, text=True).stdout
            t = time.time()
            for line in out.splitlines():
                name, mem = line.split("|", 1)
                if re.search(r"example\.com|dev-peer", name):
                    self.rows.append((t, name, round(self._mib(mem.split("/")[0].strip()), 1)))
            self.stop.wait(2.0)

    def summary(self):
        by_t, peak_c = {}, {}
        for t, n, m in self.rows:
            by_t[t] = by_t.get(t, 0) + m
            peak_c[n] = max(peak_c.get(n, 0), m)
        return {"total_peak_mib": round(max(by_t.values()), 1) if by_t else None, "per_container_peak_mib": peak_c}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--consensus", required=True, choices=["raft", "bft"])
    a = ap.parse_args(argv)
    out = ROOT / "results" / "v2" / "ledger" / "demo" / a.consensus
    out.mkdir(parents=True, exist_ok=True)
    e2cas = CAS(E2 / "cas")
    cas = CAS(out / "cas")  # isolated copy: tampering here never touches the E2 evidence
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
    e2recs = [json.loads(l) for l in (E2 / "records.jsonl").read_text().splitlines()][:N]
    checks, lat, verdicts = {}, [], []
    sampler = MemSampler()
    sampler.start()
    t_start = time.time()
    with FabricEbar() as fab:
        r = fab.register_cfg(cfg)
        assert r["ok"], r
        cfg_id = r["result"]
        assert cfg_id == ebar.cfg_id(cfg), "chaincode cfgId != Python htag"
        r = fab.register_model({k: v for k, v in entry.items() if k != "active"})
        assert r["ok"], r
        recs = []
        for e in e2recs:
            window = dequantise(e2cas.get_tagged(e["hWin"], "win"))
            rec = ebar.build_record(cas, uav_id=e["uavId"], ctr=e["ctr"], ts_client_ms=int(time.time() * 1000), window=window,
                                    model=model, model_id=model_id, rnd=entry["round"], agg_id=entry["aggId"],
                                    cfg=cfg, cfg_id=cfg_id, bg=bg)
            res = fab.record(rec)
            lat.append({"uavId": rec["uavId"], "ctr": rec["ctr"], **{k: res.get(k) for k in ("ok", "code", "submit_ms", "commit_ms", "total_ms", "blockNumber")}})
            if res["ok"]:
                recs.append(rec)
        checks["records_committed"] = f"{len(recs)}/{N}"
        # RAP against the ledger copy of every record
        view = fab.registry_view([model_id], [cfg_id])
        ledger_recs = [r for u in sorted({x["uavId"] for x in recs}) for r in fab.history(u)]
        for rec in ledger_recs:
            v = replay(rec, view, cas)
            verdicts.append({"uavId": rec["uavId"], "ctr": rec["ctr"], "kind": v.kind, "field": v.field})
        checks["rap_accept_from_ledger"] = f"{sum(v['kind'] == 'ACCEPT' for v in verdicts)}/{len(ledger_recs)}"
        # negative checks
        victim = ledger_recs[0]
        p = cas.path(victim["hPhi"])
        raw = bytearray(p.read_bytes()); raw[len(raw) // 2] ^= 1; p.write_bytes(bytes(raw))
        v = replay(victim, view, cas)
        checks["tampered_cas_object"] = f"{v.kind}:{v.field}"
        last = max((r for r in ledger_recs if r["uavId"] == victim["uavId"]), key=lambda r: r["ctr"])
        w0 = dequantise(e2cas.get_tagged(e2recs[0]["hWin"], "win"))
        def fresh(ctr, **kw):
            r = ebar.build_record(cas, uav_id=last["uavId"], ctr=ctr, ts_client_ms=int(time.time() * 1000), window=w0, model=model,
                                  model_id=model_id, rnd=entry["round"], agg_id=entry["aggId"], cfg=cfg, cfg_id=cfg_id, bg=bg)
            r.update(kw)
            return r
        res = fab.record(fresh(last["ctr"] + 1, cfgId="ab" * 32))
        checks["unregistered_cfg"] = res.get("code") or ("ACCEPTED (unexpected)" if res["ok"] else res.get("error", "")[:120])
        res = fab.record(fresh(last["ctr"] + 2))
        checks["skipped_counter"] = res.get("code") or ("ACCEPTED (unexpected)" if res["ok"] else res.get("error", "")[:120])
        res = fab.register_cfg(dict(cfg, M=cfg["M"] + 1), org="org1")
        checks["cfg_from_org1"] = res.get("code") or ("ACCEPTED (unexpected)" if res["ok"] else res.get("error", "")[:120])
    sampler.stop.set(); sampler.join(timeout=5)
    ok_lat = [x for x in lat if x["ok"]]
    def pct(key, q):
        return round(float(np.percentile([x[key] for x in ok_lat], q)), 1) if ok_lat else None
    mem = sampler.summary()
    expected = {"records_committed": f"{N}/{N}", "rap_accept_from_ledger": f"{N}/{N}", "tampered_cas_object": "TAMPER:hPhi",
                "unregistered_cfg": "UNREGISTERED_CFG", "skipped_counter": "BAD_COUNTER", "cfg_from_org1": "MSP"}
    summary = {"consensus": (ROOT / "src/chain/fabric_v2/network/.current").read_text().strip() if (ROOT / "src/chain/fabric_v2/network/.current").exists() else a.consensus,
               "n": N, "checks": checks, "expected": expected, "pass": checks == expected,
               "latency_ms": {"submit_p50": pct("submit_ms", 50), "commit_p50": pct("commit_ms", 50), "total_p50": pct("total_ms", 50),
                              "total_p95": pct("total_ms", 95), "total_max": pct("total_ms", 100)},
               "memory": mem, "wall_s": round(time.time() - t_start, 1), "model_id": model_id, "cfg_id": cfg_id}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "latencies.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lat))
    (out / "verdicts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in verdicts))
    with (out / "docker_stats.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["unix_s", "container", "mem_mib"]); w.writerows(sampler.rows)
    sys.path.insert(0, str(ROOT))
    from tools.env_fingerprint import fingerprint
    images = subprocess.run(["docker", "ps", "--format", "{{.Names}}|{{.Image}}"], capture_output=True, text=True).stdout.split()
    (out / "env.json").write_text(json.dumps({"host": fingerprint(), "containers": images,
                                              "versions": (ROOT / "src/chain/fabric_v2/network/VERSIONS").read_text()},
                                             indent=1, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in ("consensus", "checks", "pass", "latency_ms")}, indent=1))
    print("memory peak (MiB):", mem["total_peak_mib"])
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

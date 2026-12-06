"""X14a: Ed25519 sign/verify time on the laptop CPU (docs/preregistration.md "X14"), Python cryptography and Node crypto.
10,000 operations each, single thread, message = the 64-character device digest. Laptop numbers, not UAV hardware.
    PYTHONPATH=src python tools/x14_crypto_bench.py  -> results/v2/ledger/x14/crypto_bench.json
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from audit import device

ROOT = Path(__file__).resolve().parents[1]
N = 10_000
JS = r"""
const c=require('crypto');const {derivedKey}=require('./src/chain/fabric_v2/caliper/workload/common.js');
const {htag}=require('./src/chain/fabric_v2/chaincode-ebar/lib/canon');
const k=derivedKey('bench');const pub=c.createPublicKey(k);const N=%d;const s=[],v=[];
for(let i=0;i<N;i++){const m=Buffer.from(htag('dev',{uavId:'bench',ctr:i+1,tsClient:i,hWin:'a'.repeat(64)}),'ascii');
 let t=process.hrtime.bigint();const g=c.sign(null,m,k);s.push(Number(process.hrtime.bigint()-t)/1e3);
 t=process.hrtime.bigint();if(!c.verify(null,m,pub,g))throw 'bad';v.push(Number(process.hrtime.bigint()-t)/1e3);}
console.log(JSON.stringify({sign_us:s,verify_us:v,node:process.version}));
""" % N


def stats(x):
    a = np.asarray(x, float)
    return {"median_us": float(np.median(a)), "p99_us": float(np.percentile(a, 99)), "n": int(a.size)}


def main() -> None:
    k = device.derived_key("bench")
    pub = device.public_hex(k)
    s_t, v_t = [], []
    for i in range(N):
        r = {"uavId": "bench", "ctr": i + 1, "tsClient": i, "hWin": "a" * 64}
        t = time.perf_counter_ns()
        sr = device.sign(r, k)
        s_t.append((time.perf_counter_ns() - t) / 1e3)
        t = time.perf_counter_ns()
        assert device.verify(sr, pub)
        v_t.append((time.perf_counter_ns() - t) / 1e3)
    js = json.loads(subprocess.run(["node", "-e", JS], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    out = {"cpu": cpu, "python": platform.python_version(), "node": js["node"],
           "python_sign": stats(s_t), "python_verify": stats(v_t),
           "node_sign": stats(js["sign_us"]), "node_verify": stats(js["verify_us"]),
           "note": "python times include the htag message digest and hex encoding (device.sign / device.verify)"}
    p = ROOT / "results/v2/ledger/x14/crypto_bench.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1))


if __name__ == "__main__":
    main()

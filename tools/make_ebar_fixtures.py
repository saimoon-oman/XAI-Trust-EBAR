"""Generate the shared chaincode / mock-ledger-v2 fixture set (P05.3): tests/fixtures/ebar_cases/*.json.

Each case: {"name", "setup": [ops], "op": op, "expected": "OK" | reject code}. An op is
{"fn": RegisterModel|RegisterExplainerConfig|RecordDecision, "arg": <json object>, "creator": MSP, "tx_ts_ms": int}.
"expected" is computed by the Python oracle (src/chain/mock_ledger_v2.py); the JS chaincode test must agree.

    python tools/make_ebar_fixtures.py
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit import device, ebar  # noqa: E402
from audit.canon import canon_array, htag  # noqa: E402
from audit.cas import CAS  # noqa: E402
from audit.model_io import ScoringModel  # noqa: E402
from chain.mock_ledger_v2 import LedgerReject, MockLedgerV2  # noqa: E402
from models.mlp_trust import MLPTrust  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "ebar_cases"
T0 = 1_780_000_000_000
D = 6
ENDORSE = {"Org1MSP", "Org2MSP"}


def run_op(led: MockLedgerV2, op: dict) -> str:
    try:
        if op["fn"] == "RegisterModel":
            led.register_model(op["arg"], endorsers=ENDORSE)
        elif op["fn"] == "RegisterExplainerConfig":
            led.register_explainer_config(op["arg"], creator_msp=op["creator"])
        elif op["fn"] == "RecordDecision":
            led.record_decision(op["arg"], tx_ts_ms=op["tx_ts_ms"], endorsers=ENDORSE, creator_msp=op["creator"])
        elif op["fn"] == "RegisterDevices":
            led.register_devices(op["arg"], creator_msp=op["creator"], endorsers=ENDORSE)
        elif op["fn"] == "CommitDispatch":
            led.commit_dispatch(op["arg"], tx_ts_ms=op["tx_ts_ms"], endorsers=ENDORSE, creator_msp=op["creator"])
        else:
            raise ValueError(op["fn"])
        return "OK"
    except LedgerReject as e:
        return e.code


def base():
    cas = CAS(Path(tempfile.mkdtemp()) / "cas")
    rng = np.random.Generator(np.random.PCG64(0))
    model = ScoringModel.from_mlp(MLPTrust(D, (4,), seed=0), mean=np.zeros(D), std=np.ones(D))
    tid = cas.put_tagged("theta", model.theta_obj())
    bg = rng.normal(size=(3, D))
    cfg = ebar.explainer_config(M=3, h_bg=cas.put_tagged("bg", canon_array(bg)), lib_hash="1" * 64,
                                valid_from_ms=T0 - 10**6, valid_to_ms=T0 + 10**8)
    cid = ebar.cfg_id(cfg)
    entry = ebar.model_registry_entry(tid, rnd=2, agg_id="krum", update_digests=[htag("upd", {"i": 0})], anomaly_scores=[0.25], prev_model_id=None)
    recs = [ebar.build_record(cas, uav_id="uav-7", ctr=c, ts_client_ms=T0 + 1000 * c, window=rng.normal(size=D), model=model,
                              model_id=tid, rnd=2, agg_id="krum", cfg=cfg, cfg_id=cid, bg=bg) for c in (1, 2, 3)]
    m2 = ScoringModel.from_mlp(MLPTrust(D, (4,), seed=1), mean=np.zeros(D), std=np.ones(D))
    entry2 = ebar.model_registry_entry(cas.put_tagged("theta", m2.theta_obj()), rnd=3, agg_id="krum",
                                       update_digests=[htag("upd", {"i": 1})], anomaly_scores=[0.0], prev_model_id=tid)
    setup = [{"fn": "RegisterExplainerConfig", "arg": cfg, "creator": "Org2MSP", "tx_ts_ms": T0},
             {"fn": "RegisterModel", "arg": entry, "creator": "Org1MSP", "tx_ts_ms": T0}]
    return setup, recs, cfg, entry, entry2


def dec(rec, creator="Org1MSP", dt=200):
    return {"fn": "RecordDecision", "arg": rec, "creator": creator, "tx_ts_ms": rec["tsClient"] + dt}


def cases():
    setup, (r1, r2, r3), cfg, entry, entry2 = base()
    after1 = setup + [dec(r1)]
    def mod(r, **kw):
        x = copy.deepcopy(r)
        x.update(kw)
        return x
    yield "ok_first_record", setup, dec(r1)
    yield "ok_second_record", after1, dec(r2)
    yield "unregistered_model", setup, dec(mod(r1, modelId="a" * 64))
    yield "inactive_model_after_new_registration", setup + [{"fn": "RegisterModel", "arg": entry2, "creator": "Org1MSP", "tx_ts_ms": T0}], dec(r1)
    yield "model_round_mismatch", setup, dec(mod(r1, round=9))
    yield "unregistered_cfg", setup, dec(mod(r1, cfgId="b" * 64))
    yield "cfg_expired", setup, {"fn": "RecordDecision", "arg": mod(r1, tsClient=T0 + 10**8 + 5000), "creator": "Org1MSP", "tx_ts_ms": T0 + 10**8 + 5000}
    yield "hbg_mismatch", setup, dec(mod(r1, hBg="c" * 64))
    yield "counter_skip", after1, dec(r3)
    yield "counter_replay", after1, dec(r1)
    yield "counter_must_start_at_1", setup, dec(r2)
    yield "ts_skew_late", setup, dec(r1, dt=30_001)
    yield "ts_skew_early", setup, dec(r1, dt=-30_001)
    yield "ts_at_delta_ok", setup, dec(r1, dt=30_000)
    yield "bad_hctx", setup, dec(mod(r1, hCtx="d" * 64))
    yield "p_q_tampered_breaks_hctx", setup, dec(mod(r1, p_q=(r1["p_q"] + 1) % 1_000_000))
    yield "schema_bad_aggid", setup, dec(mod(r1, aggId="sum"))
    yield "schema_p_out_of_range", setup, dec(mod(r1, p_q=1_000_001))
    yield "schema_extra_field", setup, dec(mod(r1, extra="x"))
    yield "schema_bad_hex", setup, dec(mod(r1, hWin="XYZ"))
    yield "decision_from_org2_rejected", setup, dec(r1, creator="Org2MSP")
    yield "cfg_from_org1_rejected", setup[1:], {"fn": "RegisterExplainerConfig", "arg": cfg, "creator": "Org1MSP", "tx_ts_ms": T0}
    yield "duplicate_cfg", setup, setup[0]
    yield "duplicate_model", setup, setup[1]
    # P5 dispatch manifest (2026-12-04)
    W = 10 * 20_000
    def disp(mid="m-1", uav="uav-7", start=T0 + 60_000, end=None, count=10, creator="Org1MSP", tx=T0, **extra):
        d = {"missionId": mid, "uavId": uav, "startMs": start, "endMs": start + W if end is None else end, "count": count}
        d.update(extra)
        return {"fn": "CommitDispatch", "arg": d, "creator": creator, "tx_ts_ms": tx}
    yield "dispatch_ok", setup, disp()
    yield "dispatch_from_org2_rejected", setup, disp(creator="Org2MSP")
    yield "dispatch_late", setup, disp(start=T0 - 30_001)
    yield "dispatch_at_delta_ok", setup, disp(start=T0 - 30_000)
    yield "dispatch_count_too_low", setup, disp(count=9)
    yield "dispatch_duplicate", setup + [disp()], disp()
    yield "dispatch_overlap_same_uav", setup + [disp()], disp(mid="m-2", start=T0 + 60_000 + W - 1)
    yield "dispatch_back_to_back_ok", setup + [disp()], disp(mid="m-2", start=T0 + 60_000 + W)
    yield "dispatch_other_uav_ok", setup + [disp()], disp(mid="m-2", uav="uav-8")
    yield "dispatch_schema_extra_field", setup, disp(extra=1)
    yield "dispatch_schema_bad_window", setup, disp(end=T0 + 60_000)
    # X14 UAV-signed inputs (2026-12-05)
    k = device.derived_key("uav-7")
    pub = device.public_hex(k)
    def enrol(uav="uav-7", key=pub, creator="Org2MSP"):
        return {"fn": "RegisterDevices", "arg": [{"uavId": uav, "pubKey": key}], "creator": creator, "tx_ts_ms": T0}
    s1, s2 = device.sign(r1, k), device.sign(r2, k)
    swapped = mod(s1, hWin=r2["hWin"], hCtx=ebar.h_ctx(s1["modelId"], s1["cfgId"], r2["hWin"], s1["p_q"]))
    yield "device_enrol_ok", setup, enrol()
    yield "device_enrol_from_org1_rejected", setup, enrol(creator="Org1MSP")
    yield "device_enrol_duplicate", setup + [enrol()], enrol()
    yield "device_enrol_bad_key", setup, enrol(key="xy")
    yield "signed_record_ok", setup + [enrol()], dec(s1)
    yield "signed_second_record_ok", setup + [enrol(), dec(s1)], dec(s2)
    yield "enrolled_uav_unsigned_rejected", setup + [enrol()], dec(r1)
    yield "signed_window_swapped_rejected", setup + [enrol()], dec(swapped)
    yield "signature_reused_next_ctr_rejected", setup + [enrol(), dec(s1)], dec(mod(r2, sigDev=s1["sigDev"]))
    yield "signed_record_unenrolled_rejected", setup, dec(s1)
    yield "signed_record_other_key_rejected", setup + [enrol(key=device.public_hex(device.derived_key("x")))], dec(s1)
    yield "schema_bad_sigdev", setup + [enrol()], dec(mod(r1, sigDev="ab"))
    yield "device_enrol_after_first_record_rejected", setup + [dec(r1)], enrol()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.json"):
        old.unlink()
    n = 0
    for name, setup, op in cases():
        led = MockLedgerV2()
        for s in setup:
            got = run_op(led, s)
            assert got == "OK", (name, s["fn"], got)
        case = {"name": name, "setup": setup, "op": op, "expected": run_op(led, op)}
        (OUT / f"{n:02d}_{name}.json").write_text(json.dumps(case, indent=1, sort_keys=True) + "\n")
        print(f"{name:<40} {case['expected']}")
        n += 1
    print(f"{n} fixtures written to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

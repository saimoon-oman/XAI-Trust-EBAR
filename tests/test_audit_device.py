"""X14: UAV-signed inputs (docs/preregistration.md "X14"). Written before src/audit/device.py and the ledger changes."""
import copy

import numpy as np
import pytest

from audit import device, ebar
from audit.canon import canon_array, dequantise, htag
from audit.cas import CAS
from audit.model_io import ScoringModel
from audit.rap import replay
from chain.mock_ledger_v2 import LedgerReject, MockLedgerV2, RegistryView

T0 = 1_780_000_000_000
E = {"Org1MSP", "Org2MSP"}


def _setup(tmp_path, uav="uav-1", n=3):
    g = np.random.Generator(np.random.PCG64(21))
    raw = ScoringModel([g.normal(size=(6, 4)), g.normal(size=(4, 1))], [np.zeros(4), np.zeros(1)], np.zeros(6), np.ones(6))
    m = ScoringModel.from_theta(raw.theta_obj())
    cas = CAS(tmp_path / "cas")
    bg = dequantise(canon_array(g.normal(size=(4, 6))))
    cfg = ebar.explainer_config(M=4, h_bg=cas.put_tagged("bg", canon_array(bg)), lib_hash="t",
                                valid_from_ms=T0 - 10**6, valid_to_ms=T0 + 10**8, seed_rule=ebar.SEED_RULE_V2)
    cid = ebar.cfg_id(cfg)
    mid = cas.put_tagged("theta", m.theta_obj())
    entry = ebar.model_registry_entry(mid, 1, "fedavg", ["00" * 32], [0.0], None)
    recs = [ebar.build_record(cas, uav_id=uav, ctr=c, ts_client_ms=T0 + 1000 * c, window=g.normal(size=6), model=m,
                              model_id=mid, rnd=1, agg_id="fedavg", cfg=cfg, cfg_id=cid, bg=bg) for c in range(1, n + 1)]
    led = MockLedgerV2()
    led.register_explainer_config(cfg, "Org2MSP")
    led.register_model(entry, E)
    return led, cas, recs


def _tx(rec, dt=100):
    return rec["tsClient"] + dt


# ---- signatures ----
def test_message_binds_uav_ctr_ts_and_window():
    r = {"uavId": "u", "ctr": 3, "tsClient": 5, "hWin": "a" * 64}
    m = device.message(r)
    assert m == htag("dev", {"uavId": "u", "ctr": 3, "tsClient": 5, "hWin": "a" * 64})
    for k, v in (("uavId", "w"), ("ctr", 4), ("tsClient", 6), ("hWin", "b" * 64)):
        assert device.message(dict(r, **{k: v})) != m


def test_derived_key_is_deterministic_and_per_uav():
    assert device.public_hex(device.derived_key("u1")) == device.public_hex(device.derived_key("u1"))
    assert device.public_hex(device.derived_key("u1")) != device.public_hex(device.derived_key("u2"))
    assert len(device.public_hex(device.derived_key("u1"))) == 64


def test_sign_and_verify(tmp_path):
    _, _, (r1, r2, _) = _setup(tmp_path)
    k = device.derived_key("uav-1")
    s = device.sign(r1, k)
    assert "sigDev" in s and len(s["sigDev"]) == 128 and "sigDev" not in r1
    pub = device.public_hex(k)
    assert device.verify(s, pub)
    assert not device.verify(dict(s, hWin=r2["hWin"]), pub)          # operator swaps the window
    assert not device.verify(dict(s, ctr=s["ctr"] + 1), pub)         # signature reused at another counter
    assert not device.verify(s, device.public_hex(device.derived_key("other")))
    assert not device.verify(dict(s, sigDev="0" * 128), pub)
    assert not device.verify(dict(s, sigDev="zz"), pub)             # malformed -> False, never raises


def test_schema_accepts_optional_sigdev_only_in_hex128(tmp_path):
    _, _, (r1, _, _) = _setup(tmp_path)
    ebar.validate_record(r1)
    ebar.validate_record(device.sign(r1, device.derived_key("uav-1")))
    with pytest.raises(Exception):
        ebar.validate_record(dict(r1, sigDev="ab"))


# ---- ledger checks (mock ledger = oracle for the chaincode) ----
def test_unenrolled_uav_without_signature_behaves_as_before(tmp_path):
    led, _, (r1, r2, _) = _setup(tmp_path)
    led.record_decision(r1, _tx(r1), E)
    led.record_decision(r2, _tx(r2), E)


def test_enrolled_uav_signed_records_are_accepted(tmp_path):
    led, _, (r1, r2, _) = _setup(tmp_path)
    k = device.derived_key("uav-1")
    led.register_devices([{"uavId": "uav-1", "pubKey": device.public_hex(k)}], "Org2MSP", E)
    for r in (r1, r2):
        s = device.sign(r, k)
        led.record_decision(s, _tx(s), E)


@pytest.mark.parametrize("case,code", [("missing", "SIG_MISSING"), ("swapped_window", "BAD_SIG"),
                                       ("reused_at_next_ctr", "BAD_SIG"), ("unenrolled", "UNREGISTERED_DEVICE")])
def test_signature_rejections(tmp_path, case, code):
    led, _, (r1, r2, _) = _setup(tmp_path)
    k = device.derived_key("uav-1")
    if case != "unenrolled":
        led.register_devices([{"uavId": "uav-1", "pubKey": device.public_hex(k)}], "Org2MSP", E)
    s1 = device.sign(r1, k)
    if case == "missing":
        rec = r1
    elif case == "swapped_window":
        rec = dict(s1, hWin=r2["hWin"], hCtx=ebar.h_ctx(s1["modelId"], s1["cfgId"], r2["hWin"], s1["p_q"]))
    elif case == "reused_at_next_ctr":
        led.record_decision(s1, _tx(s1), E)
        rec = dict(r2, sigDev=s1["sigDev"])
    else:
        rec = s1
    with pytest.raises(LedgerReject) as e:
        led.record_decision(rec, _tx(rec), E)
    assert e.value.code == code


def test_device_enrolment_rules(tmp_path):
    led, _, _ = _setup(tmp_path)
    pub = device.public_hex(device.derived_key("uav-1"))
    with pytest.raises(LedgerReject) as e:
        led.register_devices([{"uavId": "uav-1", "pubKey": pub}], "Org1MSP", E)      # operator cannot enrol
    assert e.value.code == "MSP"
    with pytest.raises(LedgerReject) as e:
        led.register_devices([{"uavId": "uav-1", "pubKey": "xy"}], "Org2MSP", E)
    assert e.value.code == "SCHEMA"
    with pytest.raises(LedgerReject) as e:
        led.register_devices([{"uavId": "uav-1", "pubKey": pub}], "Org2MSP", {"Org2MSP"})
    assert e.value.code == "ENDORSEMENT"
    led.register_devices([{"uavId": "uav-1", "pubKey": pub}], "Org2MSP", E)
    with pytest.raises(LedgerReject) as e:                                           # no silent re-enrolment
        led.register_devices([{"uavId": "uav-1", "pubKey": pub}], "Org2MSP", E)
    assert e.value.code == "DUPLICATE"
    with pytest.raises(LedgerReject) as e:                                           # duplicate inside one batch
        led.register_devices([{"uavId": "u9", "pubKey": pub}, {"uavId": "u9", "pubKey": pub}], "Org2MSP", E)
    assert e.value.code == "DUPLICATE"
    assert "u9" not in led.devices                                                   # all-or-nothing


# ---- RAP ----
def _reg(led):
    v = led.view()
    return RegistryView(models=v.models, cfgs=v.cfgs, devices=v.devices)


def test_rap_verifies_device_signature(tmp_path):
    led, cas, (r1, r2, _) = _setup(tmp_path)
    k = device.derived_key("uav-1")
    led.register_devices([{"uavId": "uav-1", "pubKey": device.public_hex(k)}], "Org2MSP", E)
    s1 = device.sign(r1, k)
    reg = _reg(led)
    assert replay(s1, reg, cas).accept
    bad = replay(dict(s1, sigDev=device.sign(r2, k)["sigDev"]), reg, cas)
    assert (bad.accept, bad.kind, bad.field) == (False, "TAMPER", "sigDev")
    miss = replay(r1, reg, cas)                         # enrolled UAV, no signature (batched mode is not checked on-chain)
    assert (miss.accept, miss.kind, miss.field) == (False, "INVALID", "sigDev")
    unk = replay(device.sign(r1, device.derived_key("uav-1")), RegistryView(models=reg.models, cfgs=reg.cfgs), cas)
    assert (unk.accept, unk.kind, unk.field) == (False, "INVALID", "sigDev")


def test_rap_unchanged_for_unsigned_records_without_devices(tmp_path):
    led, cas, (r1, _, _) = _setup(tmp_path)
    v = led.view()
    assert replay(r1, v, cas).accept
    assert replay(copy.deepcopy(r1), RegistryView(models=v.models, cfgs=v.cfgs), cas).accept


def test_caliper_workload_key_and_signature_match_python():
    import json
    import shutil
    import subprocess
    from pathlib import Path
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parents[1]
    if not (root / "src/chain/fabric_v2/caliper/node_modules/@hyperledger/caliper-core").exists():
        pytest.skip("Caliper packages not installed (cd src/chain/fabric_v2/caliper && npm ci)")
    js = ("const {derivedKey}=require('./src/chain/fabric_v2/caliper/workload/common.js');const c=require('crypto');"
          "const {htag}=require('./src/chain/fabric_v2/chaincode-ebar/lib/canon');const k=derivedKey('u1');"
          "const r={uavId:'u1',ctr:3,tsClient:5,hWin:'a'.repeat(64)};"
          "console.log(JSON.stringify([c.createPublicKey(k).export({format:'der',type:'spki'}).slice(-32).toString('hex'),"
          "c.sign(null,Buffer.from(htag('dev',r),'ascii'),k).toString('hex')]))")
    pub, sig = json.loads(subprocess.run(["node", "-e", js], cwd=root, capture_output=True, text=True, check=True).stdout)
    k = device.derived_key("u1")
    assert pub == device.public_hex(k)
    assert sig == device.sign({"uavId": "u1", "ctr": 3, "tsClient": 5, "hWin": "a" * 64}, k)["sigDev"]


def test_enrolment_after_first_record_is_rejected(tmp_path):
    # Completeness of RAP: every record of an enrolled UAV must be signed, so a key may only be enrolled before the
    # UAV's first per-record decision (otherwise an honest unsigned record committed earlier would later fail RAP).
    led, _, (r1, _, _) = _setup(tmp_path)
    led.record_decision(r1, _tx(r1), E)
    with pytest.raises(LedgerReject) as e:
        led.register_devices([{"uavId": "uav-1", "pubKey": device.public_hex(device.derived_key("uav-1"))}], "Org2MSP", E)
    assert e.value.code == "ALREADY_ACTIVE"
    assert "uav-1" not in led.devices

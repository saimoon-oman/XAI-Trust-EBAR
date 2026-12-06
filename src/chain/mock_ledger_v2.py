"""Mock ledger v2 (P04.6): the reference oracle for the EBAR chaincode (P05).

Implements the checks of docs/threat_model.md §1.2. Endorsement: one chaincode-level policy
OutOf(2, Org1, Org2, Org3) for all functions (Fabric policies are per chaincode, not per function), plus
creator checks inside the chaincode (decisions from Org1MSP, explainer configs from Org2MSP); the
threshold t = 2 organisations of the CP1 table is kept (deviation logged for CP3).
  RegisterModel            endorsement OutOf(2, Org1, Org2, Org3); new model becomes the only active one
  RegisterExplainerConfig  creator MSP must be Org2MSP (regulator); cfgId = htag("cfg", cfg)
  RecordDecision           endorsement OutOf(2, Org1, Org2, Org3) and creator Org1MSP (MSP); then, in order:
                           schema, model registered (UNREGISTERED_MODEL) and active (INACTIVE_MODEL),
                           round/aggId match the model entry (MODEL_MISMATCH), config registered
                           (UNREGISTERED_CFG) and valid at txTs (CFG_EXPIRED), hBg matches (HBG_MISMATCH),
                           ctr == last + 1 (BAD_COUNTER), |tsClient - txTs| <= 30 s (TS_SKEW), hCtx (BAD_HCTX).
  CommitDispatch           endorsement OutOf(2) and creator Org1MSP; rules in src/audit/dispatch.py (P5, 2026-12-04).
  RegisterDevices          (X14) endorsement OutOf(2) and creator Org2MSP; [{uavId, pubKey}] all-or-nothing,
                           pubKey = raw Ed25519 key (64 hex), no re-enrolment (DUPLICATE), and not after the UAV's
                           first per-record decision (ALREADY_ACTIVE, added after the X14 runs, see prereg Deviations).
  RecordDecision (X14)     after BAD_HCTX: enrolled UAV without sigDev (SIG_MISSING), sigDev of a UAV that is not
                           enrolled (UNREGISTERED_DEVICE), signature fails (BAD_SIG). Unenrolled UAVs without sigDev:
                           unchanged.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import re

from audit import device, ebar
from audit.dispatch import DECISION_INTERVAL_MS, check_mission, min_count, validate_dispatch  # noqa: F401

ORGS = frozenset({"Org1MSP", "Org2MSP", "Org3MSP"})
DELTA_MS = 30_000
_ID64 = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class LedgerReject(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


@dataclass
class RegistryView:
    models: dict = field(default_factory=dict)
    cfgs: dict = field(default_factory=dict)
    devices: dict = field(default_factory=dict)


class MockLedgerV2:
    def __init__(self, delta_ms: int = DELTA_MS):
        self.delta_ms = delta_ms
        self._models: dict[str, dict] = {}
        self._cfgs: dict[str, dict] = {}
        self._records: dict[tuple[str, int], dict] = {}
        self._last_ctr: dict[str, int] = {}
        self._dispatch: dict[str, dict] = {}
        self.devices: dict[str, str] = {}

    # ---- registries ----
    def register_model(self, entry: dict, endorsers: set) -> str:
        if len(set(endorsers) & ORGS) < 2:
            raise LedgerReject("ENDORSEMENT", "RegisterModel needs 2 of 3 organisations")
        mid = entry["modelId"]
        if mid != entry["hTheta"]:
            raise LedgerReject("SCHEMA", "modelId must equal hTheta")
        if mid in self._models:
            raise LedgerReject("DUPLICATE", "model already registered")
        for e in self._models.values():
            e["active"] = False
        self._models[mid] = dict(entry, active=True)
        return mid

    def register_explainer_config(self, cfg: dict, creator_msp: str) -> str:
        if creator_msp != "Org2MSP":
            raise LedgerReject("MSP", "only the regulator (Org2MSP) may register explainer configs")
        cid = ebar.cfg_id(cfg)
        if cid in self._cfgs:
            raise LedgerReject("DUPLICATE", "config already registered")
        self._cfgs[cid] = copy.deepcopy(cfg)
        return cid

    def register_devices(self, entries: list, creator_msp: str, endorsers: set) -> int:
        if len(set(endorsers) & ORGS) < 2:
            raise LedgerReject("ENDORSEMENT", "RegisterDevices needs OutOf(2, Org1, Org2, Org3)")
        if creator_msp != "Org2MSP":
            raise LedgerReject("MSP", "only the regulator (Org2MSP) may enrol device keys")
        if not isinstance(entries, list) or not entries:
            raise LedgerReject("SCHEMA", "entries must be a non-empty list")
        seen = set()
        for e in entries:
            if not isinstance(e, dict) or sorted(e) != ["pubKey", "uavId"]:
                raise LedgerReject("SCHEMA", "entry fields must be exactly pubKey,uavId")
            if not (isinstance(e["uavId"], str) and _ID64.match(e["uavId"])):
                raise LedgerReject("SCHEMA", "uavId")
            if not (isinstance(e["pubKey"], str) and _HEX64.match(e["pubKey"])):
                raise LedgerReject("SCHEMA", "pubKey must be 64 hex characters")
            if e["uavId"] in self.devices or e["uavId"] in seen:
                raise LedgerReject("DUPLICATE", f"device {e['uavId']} already enrolled")
            if e["uavId"] in self._last_ctr:
                raise LedgerReject("ALREADY_ACTIVE", f"{e['uavId']} has decisions, enrol keys before the first one")
            seen.add(e["uavId"])
        for e in entries:
            self.devices[e["uavId"]] = e["pubKey"]
        return len(entries)

    # ---- decisions ----
    def record_decision(self, record: dict, tx_ts_ms: int, endorsers: set, creator_msp: str = "Org1MSP") -> None:
        if len(set(endorsers) & ORGS) < 2:
            raise LedgerReject("ENDORSEMENT", "RecordDecision needs OutOf(2, Org1, Org2, Org3)")
        if creator_msp != "Org1MSP":
            raise LedgerReject("MSP", "decisions are submitted by the operator (Org1MSP)")
        try:
            ebar.validate_record(record)
        except Exception as exc:
            raise LedgerReject("SCHEMA", str(exc)[:200]) from exc
        m = self._models.get(record["modelId"])
        if m is None:
            raise LedgerReject("UNREGISTERED_MODEL")
        if not m["active"]:
            raise LedgerReject("INACTIVE_MODEL")
        if m["round"] != record["round"] or m["aggId"] != record["aggId"]:
            raise LedgerReject("MODEL_MISMATCH")
        cfg = self._cfgs.get(record["cfgId"])
        if cfg is None:
            raise LedgerReject("UNREGISTERED_CFG")
        if not (cfg["validFrom"] <= tx_ts_ms <= cfg["validTo"]):
            raise LedgerReject("CFG_EXPIRED")
        if cfg["hBg"] != record["hBg"]:
            raise LedgerReject("HBG_MISMATCH")
        uav, ctr = record["uavId"], record["ctr"]
        if ctr != self._last_ctr.get(uav, 0) + 1:
            raise LedgerReject("BAD_COUNTER", f"expected {self._last_ctr.get(uav, 0) + 1}, got {ctr}")
        if abs(record["tsClient"] - tx_ts_ms) > self.delta_ms:
            raise LedgerReject("TS_SKEW")
        if ebar.h_ctx(record["modelId"], record["cfgId"], record["hWin"], record["p_q"]) != record["hCtx"]:
            raise LedgerReject("BAD_HCTX")
        pub = self.devices.get(uav)
        if pub is not None and "sigDev" not in record:
            raise LedgerReject("SIG_MISSING", "the UAV's key is enrolled")
        if pub is None and "sigDev" in record:
            raise LedgerReject("UNREGISTERED_DEVICE", "sigDev given but the UAV's key is not enrolled")
        if pub is not None and not device.verify(record, pub):
            raise LedgerReject("BAD_SIG")
        self._records[(uav, ctr)] = copy.deepcopy(record)
        self._last_ctr[uav] = ctr

    # ---- dispatch manifest (P5) ----
    def commit_dispatch(self, d: dict, tx_ts_ms: int, endorsers: set, creator_msp: str = "Org1MSP") -> None:
        if len(set(endorsers) & ORGS) < 2:
            raise LedgerReject("ENDORSEMENT", "CommitDispatch needs OutOf(2, Org1, Org2, Org3)")
        if creator_msp != "Org1MSP":
            raise LedgerReject("MSP", "dispatches are committed by the operator (Org1MSP)")
        bad = validate_dispatch(d)
        if bad:
            raise LedgerReject("SCHEMA", bad)
        if d["missionId"] in self._dispatch:
            raise LedgerReject("DUPLICATE", "mission already dispatched")
        if d["startMs"] < tx_ts_ms - self.delta_ms:
            raise LedgerReject("LATE_DISPATCH", "the dispatch must be committed before the mission starts")
        if d["count"] < min_count(d):
            raise LedgerReject("COUNT_TOO_LOW", f"count must be >= {min_count(d)} for this window")
        for o in self._dispatch.values():
            if o["uavId"] == d["uavId"] and d["startMs"] < o["endMs"] and o["startMs"] < d["endMs"]:
                raise LedgerReject("OVERLAP", f"overlaps mission {o['missionId']}")
        self._dispatch[d["missionId"]] = dict(copy.deepcopy(d), txTs=tx_ts_ms)

    def dispatch(self, mission_id: str) -> dict:
        if mission_id not in self._dispatch:
            raise LedgerReject("NOT_FOUND")
        return copy.deepcopy(self._dispatch[mission_id])

    def check_mission(self, mission_id: str) -> dict:
        d = self.dispatch(mission_id)
        return check_mission(d, self.records(d["uavId"]))

    # ---- reads ----
    def records(self, uav_id: str) -> list[dict]:
        return [copy.deepcopy(r) for (u, _), r in sorted(self._records.items()) if u == uav_id]

    def view(self) -> RegistryView:
        return RegistryView(models=copy.deepcopy(self._models), cfgs=copy.deepcopy(self._cfgs), devices=dict(self.devices))

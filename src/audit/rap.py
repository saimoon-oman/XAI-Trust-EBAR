"""Replay Audit Protocol (P04.5; A §4.3, docs/threat_model.md P4).

replay(record, registry_view, cas) -> Verdict(accept, kind, field, reason)
  kind: ACCEPT | TAMPER (stored bytes or record fields inconsistent) | NONDETERMINISM (stored bytes all
  verify but recomputation differs) | UNREGISTERED | UNAVAILABLE (evidence missing) | INVALID (malformed).
Order: casPtr format -> manifest (hash-verified) vs record -> schema -> registries -> hCtx -> evidence
objects (hash-verified) -> recompute p and phi.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import device, ebar
from .canon import canon_array, quantise
from .cas import CAS, CASIntegrityError, CASMissingError
from .model_io import ScoringModel, model_from_theta  # noqa: F401

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Verdict:
    accept: bool
    kind: str
    field: str | None = None
    reason: str = ""


def _bad(kind, field, reason):
    return Verdict(False, kind, field, reason)


def _fetch(cas: CAS, digest: str, tag: str, field: str):
    try:
        return cas.get_tagged(digest, tag), None
    except CASMissingError:
        return None, _bad("UNAVAILABLE", field, f"CAS object {digest[:12]}… not found")
    except CASIntegrityError as e:
        return None, _bad("TAMPER", field, str(e))


def replay(record: dict, registry, cas: CAS) -> Verdict:
    ptr = record.get("casPtr")
    if not isinstance(ptr, str) or not _HEX64.match(ptr):
        return _bad("INVALID", "casPtr", "casPtr is not a sha256 hex digest")
    manifest, err = _fetch(cas, ptr, "manifest", "casPtr")
    if err:
        return err
    stored = manifest.get("record", {})
    diffs = [k for k in ebar.CORE_FIELDS if stored.get(k) != record.get(k)]
    if len(diffs) == 1:
        return _bad("TAMPER", diffs[0], "record field differs from the hash-bound bundle manifest")
    if diffs:
        return _bad("TAMPER", "casPtr", f"casPtr points to a different bundle ({len(diffs)} fields differ)")
    try:
        ebar.validate_record(record)
    except Exception as e:  # jsonschema.ValidationError
        return _bad("INVALID", getattr(e, "path", [None])[0] if getattr(e, "path", None) else None, str(e)[:200])

    # The model must be registered. Whether it was the ACTIVE model at commit time is enforced by the chaincode
    # (INACTIVE_MODEL) and is not re-checked here: an honest record must still replay after a newer model has
    # superseded its model (P4 completeness). In batched mode this means RAP cannot detect use of a superseded model.
    entry = registry.models.get(record["modelId"])
    if entry is None:
        return _bad("UNREGISTERED", "modelId", "model not registered")
    if entry["round"] != record["round"]:
        return _bad("TAMPER", "round", "round differs from the model registry entry")
    if entry["aggId"] != record["aggId"]:
        return _bad("TAMPER", "aggId", "aggregator differs from the model registry entry")
    cfg = registry.cfgs.get(record["cfgId"])
    if cfg is None:
        return _bad("UNREGISTERED", "cfgId", "explainer config not registered")
    if ebar.cfg_id(cfg) != record["cfgId"]:
        return _bad("TAMPER", "cfgId", "registry config does not hash to cfgId")
    if cfg["hBg"] != record["hBg"]:
        return _bad("TAMPER", "hBg", "background hash differs from the registered config")
    if ebar.h_ctx(record["modelId"], record["cfgId"], record["hWin"], record["p_q"]) != record["hCtx"]:
        return _bad("TAMPER", "hCtx", "hCtx does not recompute")

    # X14: UAV-signed inputs. An enrolled UAV's record must carry a valid sigDev. Without enrolled devices (all
    # experiments before X14) records without sigDev replay as before.
    devices = getattr(registry, "devices", None) or {}
    pub = devices.get(record["uavId"])
    if "sigDev" in record or pub is not None:
        if pub is None:
            return _bad("INVALID", "sigDev", "signed record of a UAV whose key is not enrolled")
        if "sigDev" not in record:
            return _bad("INVALID", "sigDev", "the UAV's key is enrolled but the record is not signed")
        if not device.verify(record, pub):
            return _bad("TAMPER", "sigDev", "device signature does not verify")

    objs = manifest.get("objects", {})
    for name, field in (("win", "hWin"), ("theta", "modelId"), ("bg", "hBg"), ("phi", "hPhi")):
        if objs.get(name) != record[field]:
            return _bad("TAMPER", field, f"manifest object '{name}' does not match record field")
    win, err = _fetch(cas, record["hWin"], "win", "hWin")
    if err:
        return err
    theta, err = _fetch(cas, record["modelId"], "theta", "modelId")
    if err:
        return err
    bg, err = _fetch(cas, record["hBg"], "bg", "hBg")
    if err:
        return err
    phi_obj, err = _fetch(cas, record["hPhi"], "phi", "hPhi")
    if err:
        return err

    from .canon import dequantise
    try:
        model = model_from_theta(theta)
    except ValueError as e:
        return _bad("INVALID", "modelId", str(e))
    window = dequantise(win)
    p_q = quantise(model.predict_p(window[None, :])[0])
    if p_q != record["p_q"]:
        return _bad("NONDETERMINISM", "p_q", f"recomputed p_q {p_q} != recorded {record['p_q']}")
    try:
        seed = ebar.seed_for(cfg, record["cfgId"], record["uavId"], record["ctr"])
    except ValueError as e:
        return _bad("INVALID", "cfgId", str(e))
    phi = ebar.explain(model, window, dequantise(bg), cfg, seed)
    if canon_array(phi) != phi_obj:
        return _bad("NONDETERMINISM", "hPhi", "recomputed explanation differs from the stored one")
    return Verdict(True, "ACCEPT", None, "bit-exact replay")


from .dispatch import check_mission  # noqa: E402,F401  (re-exported: mission-level omission check, P5)


def check_omission(counters: list[int], expected: int) -> list[int]:
    """Counters missing from 1..expected (dispatch manifest), i.e. omission evidence (P5)."""
    have = set(int(c) for c in counters)
    return [c for c in range(1, int(expected) + 1) if c not in have]

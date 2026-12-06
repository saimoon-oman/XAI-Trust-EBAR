"""UAV-signed inputs (X14, docs/preregistration.md "X14").

A UAV signs m = htag("dev", {uavId, ctr, tsClient, hWin}) with its Ed25519 key. The regulator (Org2MSP) enrols the
public key on the ledger. The record carries the signature as the optional field sigDev (128 hex characters). The
chaincode (RecordDecision) and RAP verify it. Ed25519 signing is deterministic, so a signed record is reproducible.
derived_key() derives a test/benchmark key from the UAV id. A real UAV would generate its key in secure hardware.
"""
from __future__ import annotations

import hashlib
import re

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from .canon import htag

MSG_FIELDS = ("uavId", "ctr", "tsClient", "hWin")
_HEX = re.compile(r"^[0-9a-f]+$")


def message(record: dict) -> str:
    """Hex digest the UAV signs (its ASCII bytes are the Ed25519 message)."""
    return htag("dev", {k: record[k] for k in MSG_FIELDS})


def derived_key(uav_id: str) -> Ed25519PrivateKey:
    """Benchmark key: seed = sha256("x14dev|" + uavId). Same derivation as the Caliper workload (common.js)."""
    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(b"x14dev|" + uav_id.encode()).digest())


def public_hex(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


def sign(record: dict, key: Ed25519PrivateKey) -> dict:
    """Copy of the record with sigDev set."""
    return dict(record, sigDev=key.sign(message(record).encode("ascii")).hex())


def verify(record: dict, pub_hex: str) -> bool:
    sig, pub = record.get("sigDev"), pub_hex
    if not (isinstance(sig, str) and len(sig) == 128 and _HEX.match(sig)):
        return False
    if not (isinstance(pub, str) and len(pub) == 64 and _HEX.match(pub)):
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub)).verify(bytes.fromhex(sig), message(record).encode("ascii"))
        return True
    except (InvalidSignature, ValueError):
        return False

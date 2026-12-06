"""Canonicalisation and hashing for EBAR (P04.1). Security-critical: see tests/test_audit_canon.py.

* quantise(x, q=1e-6) -> int (or int64 array): round half-to-even, NaN/inf rejected, overflow checked.
* canon_json(obj) -> bytes: sorted keys, no whitespace, UTF-8, integers only (floats raise TypeError).
* canon_array(a) -> {"shape": [...], "qexp": 6, "data": [ints]}: the canonical form of a float array.
* H(b) = sha256(b).hexdigest(); htag(tag, obj) = H(tag || 0x00 || canon_json(obj)) (domain separation).
  The tagged bytes are also what the CAS stores, so a CAS address equals the on-chain hash field.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

QEXP = 6
Q = 10.0 ** -QEXP
_INT64_LIMIT = 2 ** 63 - 1024  # margin below int64 max (float64 cannot represent every integer near 2**63)


def quantise(x, q: float = Q):
    """Round x/q half-to-even to int64. Scalar -> Python int; array -> np.int64 array."""
    a = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("cannot quantise NaN or infinite values")
    scaled = a / q
    if np.any(np.abs(scaled) > _INT64_LIMIT):
        raise OverflowError("value too large to quantise into int64")
    r = np.rint(scaled)  # IEEE round-half-to-even
    r = r + 0.0          # -0.0 -> 0.0
    out = r.astype(np.int64)
    return int(out) if out.ndim == 0 else out


def canon_array(a) -> dict:
    """Canonical float array. NaN (a missing value) is encoded as JSON null, never as a number;
    +/-inf is rejected. Missing and 0 therefore hash differently."""
    arr = np.asarray(a, dtype=np.float64).reshape(-1)
    if np.any(np.isinf(arr)):
        raise ValueError("cannot canonicalise infinite values")
    miss = np.isnan(arr)
    q = quantise(np.where(miss, 0.0, arr)).tolist()
    data = [None if m else v for v, m in zip(q, miss)]
    return {"shape": [int(s) for s in np.shape(a)], "qexp": QEXP, "data": data}


def dequantise(obj: dict) -> np.ndarray:
    if obj.get("qexp") != QEXP:
        raise ValueError(f"unsupported quantisation exponent {obj.get('qexp')}")
    vals = np.array([np.nan if v is None else float(v) * Q for v in obj["data"]], dtype=np.float64)
    if any(v is not None and (not isinstance(v, int) or isinstance(v, bool)) for v in obj["data"]):
        raise ValueError("canonical array data must be integers or null")
    return vals.reshape(obj["shape"])


def _check(obj: Any, path: str = "$"):
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        raise TypeError(f"float at {path}: quantise before canonicalising")
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"non-string key at {path}")
            out[k] = _check(v, f"{path}.{k}")
        return out
    if isinstance(obj, (list, tuple)):
        return [_check(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"unsupported type {type(obj).__name__} at {path}")


def canon_json(obj: Any) -> bytes:
    return json.dumps(_check(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def H(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tagged_bytes(tag: str, obj: Any) -> bytes:
    if not tag or "\x00" in tag or not tag.isascii():
        raise ValueError("tag must be non-empty ASCII without NUL")
    return tag.encode("ascii") + b"\x00" + canon_json(obj)


def htag(tag: str, obj: Any) -> str:
    return H(tagged_bytes(tag, obj))

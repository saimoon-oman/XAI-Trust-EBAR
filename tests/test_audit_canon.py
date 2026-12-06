"""P04.1/P04.3/P04.4 tests: canonicalisation, Merkle tree, content-addressed store (written before use)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from audit.canon import H, canon_array, canon_json, dequantise, htag, quantise, tagged_bytes  # noqa: E402
from audit.cas import CAS, CASIntegrityError, CASMissingError  # noqa: E402
from audit.merkle import merkle_proof, merkle_root, verify_proof  # noqa: E402


# ---------------- canonicalisation ----------------
def test_quantise_half_to_even_and_scalar_types():
    # exact halves (x/q computed in float64; 2.5e-6/1e-6 is 2.5000000000000004, so test halves with q = 1)
    assert quantise(2.5, q=1.0) == 2 and quantise(3.5, q=1.0) == 4 and quantise(-2.5, q=1.0) == -2
    assert quantise(0.5, q=1.0) == 0 and quantise(1.5, q=1.0) == 2
    assert quantise(0.0000005) == 0 and quantise(0.0000015) == 2  # exact in float64: 0.5 and 1.5
    assert isinstance(quantise(1.25), int)
    arr = quantise(np.array([0.1, -0.2]))
    assert arr.dtype == np.int64 and arr.tolist() == [100000, -200000]


def test_quantise_rejects_nan_inf_and_overflow():
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            quantise(bad)
    with pytest.raises(OverflowError):
        quantise(1e13)  # 1e19 > int64 max after scaling
    with pytest.raises(ValueError):
        quantise(np.array([1.0, np.nan]))


def test_negative_zero_hashes_like_zero():
    assert canon_json(canon_array(np.array([-0.0]))) == canon_json(canon_array(np.array([0.0])))
    assert quantise(-0.0) == 0


def test_dict_key_order_does_not_change_hash():
    a = {"b": 1, "a": [1, 2, {"z": 0, "y": "x"}]}
    b = {"a": [1, 2, {"y": "x", "z": 0}], "b": 1}
    assert canon_json(a) == canon_json(b) and H(canon_json(a)) == H(canon_json(b))


def test_canon_json_forbids_floats_and_is_compact_utf8():
    with pytest.raises(TypeError):
        canon_json({"x": 1.5})
    with pytest.raises(TypeError):
        canon_json([np.float64(0.0)])
    assert canon_json({"k": "é", "n": [1, 2]}) == '{"k":"é","n":[1,2]}'.encode("utf-8")
    assert canon_json({"i": np.int64(3)}) == b'{"i":3}'


def test_canon_array_roundtrip_and_shape():
    x = np.array([[0.123456789, -1.0], [2.5, 3.0000004]])
    obj = canon_array(x)
    assert obj["shape"] == [2, 2] and obj["qexp"] == 6
    back = dequantise(obj)
    assert back.shape == (2, 2) and np.allclose(back, x, atol=5e-7)
    assert canon_array(back) == obj  # quantisation is idempotent


def test_golden_vector():
    """Fixed bytes -> fixed digests. Changing canonicalisation breaks every stored record: do not edit."""
    obj = {"uavId": "d1", "ctr": 7, "w": canon_array(np.array([0.5, -0.25, 1e-6]))}
    assert canon_json(obj) == b'{"ctr":7,"uavId":"d1","w":{"data":[500000,-250000,1],"qexp":6,"shape":[3]}}'
    assert H(canon_json(obj)) == hashlib.sha256(canon_json(obj)).hexdigest()
    assert H(canon_json(obj)) == "ac4b8d48668516ad14b91fbf9c9ad48660f9796dd7573ce31ef455d77a438669"  # sha256 of the literal bytes above (hashlib, independent of canon_json)
    assert htag("win", obj) == "29a72bc76ed4a88dc711df71fa4c7600f944b2428a1fedc6452d7cc223fb59ff"  # sha256(b"win\x00" + literal bytes)


def test_domain_separation():
    obj = {"a": 1}
    assert htag("win", obj) != htag("phi", obj)
    assert tagged_bytes("win", obj).startswith(b"win\x00")
    assert htag("win", obj) == H(tagged_bytes("win", obj))
    with pytest.raises(ValueError):
        htag("bad\x00tag", obj)


# ---------------- Merkle ----------------
def _leaves(n):
    return [hashlib.sha256(bytes([i])).hexdigest() for i in range(n)]


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 15])
def test_merkle_inclusion_proofs_verify(n):
    leaves = _leaves(n)
    root = merkle_root(leaves)
    for i in range(n):
        assert verify_proof(leaves[i], merkle_proof(leaves, i), root)


def test_merkle_rejects_wrong_leaf_order_and_second_preimage():
    leaves = _leaves(4)
    root = merkle_root(leaves)
    assert not verify_proof(_leaves(5)[4], merkle_proof(leaves, 0), root)
    assert merkle_root(leaves[::-1]) != root
    # an internal node presented as a leaf must not verify (domain separation 0x00 / 0x01)
    l0 = hashlib.sha256(b"\x00" + bytes.fromhex(leaves[0])).digest()
    l1 = hashlib.sha256(b"\x00" + bytes.fromhex(leaves[1])).digest()
    internal = hashlib.sha256(b"\x01" + l0 + l1).hexdigest()
    assert merkle_root([internal, merkle_root(leaves[2:])]) != root
    with pytest.raises(ValueError):
        merkle_root([])


def test_merkle_odd_leaf_is_duplicated():
    a, b, c = _leaves(3)
    assert merkle_root([a, b, c]) == merkle_root([a, b, c, c])


# ---------------- CAS ----------------
def test_cas_put_get_roundtrip_and_atomic_layout(tmp_path):
    cas = CAS(tmp_path / "cas")
    d = cas.put_tagged("win", {"x": [1, 2]})
    assert d == htag("win", {"x": [1, 2]})
    p = cas.path(d)
    assert p.parent.name == d[2:4] and p.parent.parent.name == d[:2] and p.name == d
    assert cas.get_tagged(d, "win") == {"x": [1, 2]}
    assert not list((tmp_path / "cas").rglob("*.tmp"))
    assert cas.put_tagged("win", {"x": [1, 2]}) == d  # idempotent


def test_cas_detects_byte_flip_and_missing(tmp_path):
    cas = CAS(tmp_path / "cas")
    d = cas.put_tagged("phi", {"v": [3]})
    p = cas.path(d)
    raw = bytearray(p.read_bytes())
    raw[-2] ^= 0x01
    p.write_bytes(bytes(raw))
    with pytest.raises(CASIntegrityError):
        cas.get(d)
    with pytest.raises(CASMissingError):
        cas.get("0" * 64)


def test_cas_tag_mismatch_is_rejected(tmp_path):
    cas = CAS(tmp_path / "cas")
    d = cas.put_tagged("bg", {"v": 1})
    with pytest.raises(CASIntegrityError):
        cas.get_tagged(d, "phi")


def test_missing_values_are_null_not_zero_and_roundtrip():
    a, z = canon_array(np.array([1.0, np.nan])), canon_array(np.array([1.0, 0.0]))
    assert a["data"] == [1000000, None] and htag("win", a) != htag("win", z)
    back = dequantise(a)
    assert back[0] == 1.0 and np.isnan(back[1])
    with pytest.raises(ValueError):
        canon_array(np.array([np.inf]))

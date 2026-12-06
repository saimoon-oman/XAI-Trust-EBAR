"""Binary Merkle tree over hex digests (P04.4). Leaves 0x00||h, internal nodes 0x01||l||r; odd node duplicated."""
from __future__ import annotations

import hashlib


def _leaf(h: str) -> bytes:
    return hashlib.sha256(b"\x00" + bytes.fromhex(h)).digest()


def _node(l: bytes, r: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + l + r).digest()


def _levels(leaves: list[str]) -> list[list[bytes]]:
    if not leaves:
        raise ValueError("Merkle tree needs at least one leaf")
    level = [_leaf(h) for h in leaves]
    levels = [level]
    while len(level) > 1:
        if len(level) % 2:
            level = level + [level[-1]]
            levels[-1] = level
        level = [_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        levels.append(level)
    return levels


def merkle_root(leaves: list[str]) -> str:
    return _levels(leaves)[-1][0].hex()


def merkle_proof(leaves: list[str], index: int) -> list[tuple[str, str]]:
    """Inclusion proof: list of (sibling_hex, side) with side 'L' if the sibling is on the left."""
    proof = []
    for level in _levels(leaves)[:-1]:
        sib = index ^ 1
        proof.append((level[sib].hex(), "L" if sib < index else "R"))
        index //= 2
    return proof


def verify_proof(leaf: str, proof: list[tuple[str, str]], root: str) -> bool:
    h = _leaf(leaf)
    for sib_hex, side in proof:
        sib = bytes.fromhex(sib_hex)
        h = _node(sib, h) if side == "L" else _node(h, sib)
    return h.hex() == root

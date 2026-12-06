"""Content-addressed store (P04.3): cas/sha256/ab/cd/<digest>; atomic writes; hash verified on every read."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .canon import H, tagged_bytes


class CASMissingError(KeyError):
    pass


class CASIntegrityError(ValueError):
    pass


class CAS:
    def __init__(self, root: str | Path):
        self.root = Path(root) / "sha256"
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"not a sha256 hex digest: {digest!r}")
        return self.root / digest[:2] / digest[2:4] / digest

    def put(self, data: bytes) -> str:
        d = H(data)
        p = self.path(d)
        if p.exists():
            return d
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return d

    def get(self, digest: str) -> bytes:
        p = self.path(digest)
        if not p.exists():
            raise CASMissingError(digest)
        data = p.read_bytes()
        if H(data) != digest:
            raise CASIntegrityError(f"content of {digest} does not match its address")
        return data

    def has(self, digest: str) -> bool:
        return self.path(digest).exists()

    def put_tagged(self, tag: str, obj: Any) -> str:
        return self.put(tagged_bytes(tag, obj))

    def get_tagged(self, digest: str, tag: str) -> Any:
        data = self.get(digest)
        prefix = tag.encode("ascii") + b"\x00"
        if not data.startswith(prefix):
            raise CASIntegrityError(f"object {digest} is not tagged '{tag}'")
        return json.loads(data[len(prefix):].decode("utf-8"))

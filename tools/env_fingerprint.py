"""Print a JSON fingerprint of the execution environment (P00.7).

Fields: python, numpy, BLAS config (from numpy.show_config), CPU model, nproc,
total RAM, git sha and the sha256 of the lock file. No wall-clock time is
included, so two calls on the same machine and commit give identical output.

Usage: python tools/env_fingerprint.py [--lock requirements-lock.txt]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _total_ram_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _git_sha(root: Path) -> str | None:
    # Inside Docker there is no .git; allow the caller to pass the sha in.
    env_sha = os.environ.get("XAI_GIT_SHA")
    if env_sha:
        return env_sha
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty(root: Path) -> bool | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _numpy_config() -> dict:
    import numpy as np

    info: dict = {"version": np.__version__}
    try:
        cfg = np.show_config(mode="dicts")
        info["build_dependencies"] = cfg.get("Build Dependencies", {})
        info["simd"] = cfg.get("SIMD Extensions", {})
    except TypeError:  # very old numpy without mode=
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            np.show_config()
        info["show_config_text"] = buf.getvalue()
    return info


def fingerprint(lock_path: Path | None = None, root: Path = REPO_ROOT) -> dict:
    lock_path = lock_path or root / "requirements-lock.txt"
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "numpy": _numpy_config(),
        "blas_threads_env": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "nproc": os.cpu_count(),
        "ram_total_bytes": _total_ram_bytes(),
        "git_sha": _git_sha(root),
        "git_dirty": _git_dirty(root),
        "lock_file": str(lock_path.relative_to(root)) if lock_path.is_relative_to(root) else str(lock_path),
        "lock_sha256": _sha256(lock_path),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lock", type=Path, default=None, help="lock file to hash")
    ap.add_argument("--out", type=Path, default=None, help="also write the JSON to this file")
    args = ap.parse_args(argv)
    lock = args.lock.resolve() if args.lock else None
    text = json.dumps(fingerprint(lock), indent=2, sort_keys=True, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

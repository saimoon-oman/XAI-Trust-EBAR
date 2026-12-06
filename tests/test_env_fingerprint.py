import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.env_fingerprint import fingerprint  # noqa: E402

REQUIRED = {
    "python", "numpy", "blas_threads_env", "cpu_model", "nproc",
    "ram_total_bytes", "git_sha", "lock_sha256",
}


def test_has_required_fields():
    fp = fingerprint()
    assert REQUIRED <= fp.keys()
    assert fp["python"]["version"].count(".") == 2
    assert fp["numpy"]["version"]
    assert isinstance(fp["nproc"], int) and fp["nproc"] >= 1
    assert fp["ram_total_bytes"] is None or fp["ram_total_bytes"] > 0


def test_lock_sha_matches_file(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text("numpy==1.0\n")
    fp = fingerprint(lock)
    assert fp["lock_sha256"] == hashlib.sha256(b"numpy==1.0\n").hexdigest()


def test_missing_lock_is_null(tmp_path):
    assert fingerprint(tmp_path / "nope.txt")["lock_sha256"] is None


def test_git_sha_env_override(monkeypatch):
    monkeypatch.setenv("XAI_GIT_SHA", "abc123")
    assert fingerprint()["git_sha"] == "abc123"


def test_deterministic_and_json_cli():
    # No wall-clock fields: two calls must be identical.
    assert fingerprint() == fingerprint()
    out = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "env_fingerprint.py")],
        capture_output=True, text=True, check=True,
    )
    assert REQUIRED <= json.loads(out.stdout).keys()

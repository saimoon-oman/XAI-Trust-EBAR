"""P05.3: the shared fixture set must reproduce under the Python oracle (mock ledger v2); the JS chaincode
test (src/chain/fabric_v2/chaincode-ebar/test/fixtures.test.js) checks the same files, and the Merkle
fixture below ties src/audit/merkle.py to the chaincode's VerifyInclusion."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from chain.mock_ledger_v2 import MockLedgerV2  # noqa: E402
from tools.make_ebar_fixtures import run_op  # noqa: E402

FILES = sorted((ROOT / "tests" / "fixtures" / "ebar_cases").glob("*.json"))


def test_fixture_set_is_present():
    assert len(FILES) >= 20


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_oracle_reproduces_fixture(path):
    c = json.loads(path.read_text())
    led = MockLedgerV2()
    for s in c["setup"]:
        assert run_op(led, s) == "OK"
    assert run_op(led, c["op"]) == c["expected"]


def test_python_merkle_proof_verifies_in_chaincode():
    import hashlib
    from audit.merkle import merkle_proof, merkle_root
    hs = [hashlib.sha256(bytes([i])).hexdigest() for i in range(5)]
    proof = [list(p) for p in merkle_proof(hs, 4)]
    js = ("const {verifyInclusion}=require('./lib/canon');"
          f"process.stdout.write(String(verifyInclusion('{hs[4]}', {json.dumps(proof)}, '{merkle_root(hs)}')))")
    cc = ROOT / "src" / "chain" / "fabric_v2" / "chaincode-ebar"
    if not (cc / "node_modules").exists():
        pytest.skip("chaincode node_modules not installed")
    out = subprocess.run(["node", "-e", js], cwd=cc, capture_output=True, text=True, check=True)
    assert out.stdout == "true"

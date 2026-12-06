import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chain.mock_ledger import MockLedger


def test_successful_commit_extends_chain():
    ledger = MockLedger(failure_rate=0.0, seed=0)
    r = ledger.update_trust_score("uav-001", 0.87, hashlib.sha256(b"expl").hexdigest())
    assert r["success"] is True
    assert len(ledger.chain) == 1
    assert ledger.chain[0].index == 0


def test_chain_hash_linking_and_verification():
    ledger = MockLedger(failure_rate=0.0, seed=1)
    for i in range(5):
        ledger.update_trust_score(f"uav-{i}", 0.5, hashlib.sha256(str(i).encode()).hexdigest())
    assert ledger.verify_chain() is True
    for i in range(1, len(ledger.chain)):
        assert ledger.chain[i].prev_hash == ledger.chain[i - 1].hash


def test_tamper_detection():
    ledger = MockLedger(failure_rate=0.0, seed=2)
    ledger.update_trust_score("uav-x", 0.9, "h1")
    ledger.update_trust_score("uav-x", 0.1, "h2")
    assert ledger.verify_chain() is True
    ledger.chain[0].score = 0.0  # tamper after the fact
    assert ledger.verify_chain() is False


def test_get_trust_history_filters_by_uav():
    ledger = MockLedger(failure_rate=0.0, seed=3)
    ledger.update_trust_score("uav-a", 0.5, "ha")
    ledger.update_trust_score("uav-b", 0.6, "hb")
    ledger.update_trust_score("uav-a", 0.4, "ha2")
    history = ledger.get_trust_history("uav-a")
    assert len(history) == 2
    assert all(h["uav_id"] == "uav-a" for h in history)


def test_full_failure_rate_never_appends():
    ledger = MockLedger(failure_rate=1.0, seed=4)
    r = ledger.update_trust_score("uav-z", 0.5, "h")
    assert r["success"] is False
    assert len(ledger.chain) == 0


def test_benchmark_reports_required_metrics():
    ledger = MockLedger(failure_rate=0.05, latency_mean_ms=5, latency_std_ms=1, seed=5)
    result = ledger.benchmark(num_transactions=50)
    assert result["num_transactions"] == 50
    assert 0.0 <= result["success_rate"] <= 1.0
    assert result["throughput_tps"] > 0
    assert result["latency_ms_min"] <= result["latency_ms_avg"] <= result["latency_ms_max"]


def test_persist_path_writes_jsonl(tmp_path):
    out = tmp_path / "ledger.jsonl"
    ledger = MockLedger(failure_rate=0.0, seed=6, persist_path=str(out))
    ledger.update_trust_score("uav-p", 0.5, "hp")
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["uav_id"] == "uav-p"

"""Dependency-free mock Caliper-style ledger (guideline Section 6.2).

Fast stand-in for real Hyperledger Fabric + Caliper (Section 6.1), used
for day-to-day development, for prototyping the trust-score +
explanation-hash atomic-commit pattern before wiring it into real
chaincode, and as a fallback when Docker is unavailable. Modeled
per-transaction latency (mean/std, configurable) approximates
consensus/network overhead so throughput/latency numbers are
*directionally* comparable to a real Fabric network, even though the
absolute magnitudes will differ (Section 6.2's "cross-check" requirement).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

GENESIS_HASH = "0" * 64


def _hash_block(index: int, prev_hash: str, uav_id: str, score: float,
                 explanation_hash: str, timestamp: float) -> str:
    payload = f"{index}|{prev_hash}|{uav_id}|{score}|{explanation_hash}|{timestamp}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class Block:
    index: int
    uav_id: str
    score: float
    explanation_hash: str
    timestamp: float
    prev_hash: str
    hash: str

    def to_dict(self) -> dict:
        return {
            "index": self.index, "uav_id": self.uav_id, "score": self.score,
            "explanation_hash": self.explanation_hash, "timestamp": self.timestamp,
            "prev_hash": self.prev_hash, "hash": self.hash,
        }


class MockLedger:
    def __init__(self, latency_mean_ms: float = 45.0, latency_std_ms: float = 12.0,
                 failure_rate: float = 0.0, seed: int = 0,
                 persist_path: Optional[str] = None):
        """latency_* model per-transaction commit latency (ms); failure_rate
        models a fraction of submissions that fail (e.g. endorsement
        disagreement) and are not appended to the chain."""
        self.latency_mean_ms = latency_mean_ms
        self.latency_std_ms = latency_std_ms
        self.failure_rate = failure_rate
        self.rng = np.random.default_rng(seed)
        self.chain: List[Block] = []
        self.persist_path = Path(persist_path) if persist_path else None
        if self.persist_path:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            self.persist_path.write_text("")  # fresh append-only log

    def _last_hash(self) -> str:
        return self.chain[-1].hash if self.chain else GENESIS_HASH

    def update_trust_score(self, uav_id: str, score: float, explanation_hash: str,
                            timestamp: Optional[float] = None) -> dict:
        """Atomically commits (trust score, explanation hash) in one transaction,
        per the guideline's audit-trail requirement (Section 6.1 step 6).
        Returns a dict with success flag and simulated latency in ms."""
        t0 = time.perf_counter()
        sim_latency_ms = max(0.0, self.rng.normal(self.latency_mean_ms, self.latency_std_ms))
        timestamp = timestamp if timestamp is not None else time.time()

        success = self.rng.random() >= self.failure_rate
        result = {"success": success, "latency_ms": sim_latency_ms}

        if success:
            index = len(self.chain)
            prev_hash = self._last_hash()
            block_hash = _hash_block(index, prev_hash, uav_id, score, explanation_hash, timestamp)
            block = Block(index, uav_id, score, explanation_hash, timestamp, prev_hash, block_hash)
            self.chain.append(block)
            result["index"] = index
            result["hash"] = block_hash
            if self.persist_path:
                with self.persist_path.open("a") as f:
                    f.write(json.dumps(block.to_dict()) + "\n")

        result["wall_time_ms"] = (time.perf_counter() - t0) * 1000
        return result

    def get_trust_history(self, uav_id: str) -> List[dict]:
        return [b.to_dict() for b in self.chain if b.uav_id == uav_id]

    def verify_chain(self) -> bool:
        prev_hash = GENESIS_HASH
        for b in self.chain:
            expected = _hash_block(b.index, prev_hash, b.uav_id, b.score, b.explanation_hash, b.timestamp)
            if expected != b.hash or b.prev_hash != prev_hash:
                return False
            prev_hash = b.hash
        return True

    def benchmark(self, num_transactions: int, uav_ids: Optional[List[str]] = None) -> Dict:
        """Caliper-style benchmark: submits `num_transactions` synthetic
        updateTrustScore transactions and reports success rate, throughput
        (TPS), and read/write latency stats (min/max/avg), matching the
        System Cost table's required metrics (guideline Section 7)."""
        uav_ids = uav_ids or [f"uav-{i:03d}" for i in range(50)]
        latencies = []
        successes = 0
        start = time.perf_counter()

        for i in range(num_transactions):
            uav_id = uav_ids[i % len(uav_ids)]
            score = float(self.rng.uniform(0, 1))
            explanation_hash = hashlib.sha256(f"expl-{i}".encode()).hexdigest()
            r = self.update_trust_score(uav_id, score, explanation_hash)
            latencies.append(r["latency_ms"])
            successes += int(r["success"])

        elapsed_s = time.perf_counter() - start
        latencies = np.asarray(latencies)
        return {
            "num_transactions": num_transactions,
            "success_rate": successes / num_transactions,
            "throughput_tps": num_transactions / elapsed_s if elapsed_s > 0 else float("inf"),
            "latency_ms_min": float(latencies.min()),
            "latency_ms_max": float(latencies.max()),
            "latency_ms_avg": float(latencies.mean()),
        }

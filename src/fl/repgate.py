"""Rep-Gated aggregation (P07.1): ledger-stored reputation gating + trimmed mean on the rest.

Each round t:
  1. a_i = cosine distance of client i's update to the coordinate-wise median of all updates
     (1 - cos; 0 = same direction). Quantised to 1e-6 (audit.canon) before any use.
  2. The gate for round t is computed **only from ledger state** (models registered for rounds < t):
     walking ModelRegistry back through prevModelId, the committed anomalyScores_q give
         r_i <- 0.8 r_i + 0.2 a_i   (r_i = 0 before the first round)
         flag_i = r_i > median(r) + 3 * MAD(r)   (raw MAD; nobody is flagged if all r_i are equal)
     A client flagged in each of the last 3 committed rounds is excluded in round t.
     (One-round lag: round t's own scores are committed together with round t's model, whose hash
     depends on the gate, so they cannot gate round t. Any organisation can recompute every gate.)
  3. Trimmed mean (k = f per side, reduced to (n'-1)//2 if fewer clients remain) over the rest.
  4. The new model is registered: modelId = hTheta = htag("fl_theta", canon(global weights)),
     updRoot = Merkle root of htag("fl_update", canon(u_i)), anomalyScores_q = quantised a_i.
``use_ledger=False`` is the "Rep-Gated without ledger" ablation: same rule, history in local memory
(lost if the aggregator restarts).
"""
from __future__ import annotations

import numpy as np

from audit.canon import canon_array, htag, quantise, Q
from audit.ebar import model_registry_entry
from chain.mock_ledger_v2 import MockLedgerV2
from fl.aggregators_v2 import AggResult, _as2d, _trim

ENDORSERS = frozenset({"Org1MSP", "Org2MSP"})


def anomaly_scores(U: np.ndarray) -> np.ndarray:
    med = np.median(U, axis=0)
    nm = np.linalg.norm(med)
    nu = np.linalg.norm(U, axis=1)
    cos = (U @ med) / np.maximum(nu * nm, 1e-12)
    return np.clip(1.0 - cos, 0.0, 2.0)


def gate_from_history(history: list[list[int]], rho: float = 0.8, k_mad: float = 3.0, patience: int = 3):
    """history = committed anomalyScores_q per round, oldest first. Returns (r, consecutive_flags)."""
    if not history:
        return np.zeros(0), np.zeros(0, dtype=int)
    n = len(history[0])
    r = np.zeros(n)
    consec = np.zeros(n, dtype=int)
    for q in history:
        a = np.asarray(q, dtype=np.float64) * Q
        r = rho * r + (1 - rho) * a
        med = np.median(r)
        mad = np.median(np.abs(r - med))
        flag = r > med + k_mad * mad
        consec = np.where(flag, consec + 1, 0)
    return r, consec


class RepGate:
    def __init__(self, ledger: MockLedgerV2 | None = None, use_ledger: bool = True, rho: float = 0.8,
                 k_mad: float = 3.0, patience: int = 3):
        self.use_ledger = use_ledger
        self.ledger = (ledger or MockLedgerV2()) if use_ledger else None
        self.rho, self.k_mad, self.patience = rho, k_mad, patience
        self._local: list[list[int]] = []   # only for use_ledger=False
        self.global_flat: np.ndarray | None = None
        self.rnd = 0

    def set_context(self, global_flat: np.ndarray, rnd: int) -> None:
        self.global_flat, self.rnd = np.asarray(global_flat, dtype=np.float64), int(rnd)

    # ---- ledger reads ----
    def committed_history(self) -> list[list[int]]:
        if not self.use_ledger:
            return [list(h) for h in self._local]
        models = self.ledger.view().models
        active = [m for m in models.values() if m.get("active")]
        chain = []
        cur = active[0] if active else None
        while cur is not None:
            chain.append(cur["anomalyScores_q"])
            cur = models.get(cur["prevModelId"]) if cur["prevModelId"] else None
        return chain[::-1]

    def excluded(self) -> list[int]:
        _, consec = gate_from_history(self.committed_history(), self.rho, self.k_mad, self.patience)
        return [int(i) for i in np.flatnonzero(consec >= self.patience)]

    # ---- aggregation ----
    def __call__(self, U, f: int = 0) -> AggResult:
        U = _as2d(U)
        n = U.shape[0]
        a = anomaly_scores(U)
        a_q = [int(x) for x in quantise(a)]
        excl = self.excluded()
        keep = [i for i in range(n) if i not in excl]
        k = min(f, (len(keep) - 1) // 2)
        vec = _trim(U[keep], k)
        if self.use_ledger:
            if self.global_flat is None:
                raise RuntimeError("RepGate needs set_context(global_flat, rnd) before each round")
            new_global = self.global_flat + vec
            h_theta = htag("fl_theta", canon_array(new_global))
            upd = [htag("fl_update", canon_array(u)) for u in U]
            models = self.ledger.view().models
            prev = next((mid for mid, m in models.items() if m.get("active")), None)
            entry = model_registry_entry(h_theta, self.rnd, "repgate", upd, [x * Q for x in a_q], prev)
            self.ledger.register_model(entry, set(ENDORSERS))
        else:
            self._local.append(a_q)
        return AggResult(vec, keep, [x * Q for x in a_q], info={"excluded": excl, "k": k})

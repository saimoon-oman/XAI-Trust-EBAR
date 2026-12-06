# Threat Model and Security Properties (P01.5 draft)

Source: `docs/A_Research_Plan.md` §4, made precise. Status: **approved at CP1 (2026-12-01)**, including every item marked [CP1]. The LaTeX blocks are meant to be pasted into `paper/journal/main.tex` (P12). Items marked **[CP1]** change or tighten the plan and need user approval.

## 1. System and notation

- Ledger: Hyperledger Fabric, one channel. Implemented as a **single-host Docker emulation of a three-organisation network** (CLAUDE.md §1.8).
- Output: attack-risk score $p_t \in [0,1]$ for UAV $u$ at window $t$; trust $s_t = 1 - p_t$.
- $H$ = SHA-256. $\mathsf{canon}$ = quantise every float to $10^{-6}$ → int64, then JSON with sorted keys and no whitespace (JCS-style). $q(\cdot)$ = the same quantisation applied to a scalar.
- Domain separation: every hash is $H(\texttt{tag} \,\|\, \mathsf{canon}(x))$ with a distinct ASCII tag (`win`, `theta`, `cfg`, `bg`, `phi`, `ctx`, `seed`, `upd`). **[CP1]** The plan hashes without tags. Tags make the components' digest domains disjoint at no cost.

### 1.1 Actors and organisations

| Org (MSP) | Role | May submit |
|---|---|---|
| `Org1MSP` Operator | runs depots, aggregator, scoring service, CAS | `RegisterModel` (proposal), `RecordDecision`, `AnchorBatch` |
| `Org2MSP` Regulator / aviation authority | approves explainer configurations and background sets | `RegisterExplainerConfig` (**only** this MSP) |
| `Org3MSP` Hospital / consignee | endorses model registrations; audits | endorsement; read |
| Auditor (any party with channel read access + CAS access) | runs RAP | — |

Endorsement policies: `RegisterModel`: `OutOf(2, Org1, Org2, Org3)`; `RecordDecision`: `AND(Org1, OutOf(1, Org2, Org3))`; `RegisterExplainerConfig`: `Org2` signs and the chaincode checks the creator MSP. Variants are evaluated in C6.

### 1.2 Records (from A §4.2, with the [CP1] changes)

```
EBAR  = { v:2, uavId, ctr, tsClient, txTs, p_q, hWin, modelId, round, aggId, cfgId, hBg, hPhi, hCtx, casPtr }
cfgId := H("cfg" || canon(cfg))                     [CP1] plan: opaque id
hCtx  := H("ctx" || modelId || cfgId || hWin || p_q)
seed_t := first 8 bytes of H("seed" || cfgId || uavId || ctr)
ModelRegistry[modelId]   = { round, aggId, hTheta, updRoot, anomalyScores_q, prevModelId, active:bool }   [CP1] active flag
ExplainerRegistry[cfgId] = { method, M, quant, libHash, hBg, approvedBy=Org2MSP, validFrom, validTo }
```

`RecordDecision` accepts an EBAR iff:
1. `ModelRegistry[modelId]` exists **and is the active model for the record's round** **[CP1]**;
2. `ExplainerRegistry[cfgId]` exists, its validity window contains `txTs`, and `hBg` equals the registered value;
3. `ctr = lastCtr[uavId] + 1` (strict successor) **[CP1]** (the plan says "rejects stale counters", which still allows gaps);
4. $|tsClient - txTs| \le \Delta$;
5. `hCtx` recomputes from the record's own fields.

## 2. Adversaries

| ID | Adversary | Capabilities | Goal |
|---|---|---|---|
| A1 | Malicious operator (Org1 insider) | Full control of scoring service, CAS, Org1 peers and keys; may run the model and explainer any number of times **before** committing; chooses among registered models and approved configs | Commit a favourable score/explanation; substitute artefacts after the fact; hide decisions |
| A2 | Byzantine depots ($f$ of $K$) | Arbitrary updates; static or rotating; may know the aggregation rule and benign updates (Shejwalkar & Houmansadr 2021, Table I knowledge levels) | Degrade or steer the global model |
| A3 | Honest-but-curious aggregator | Sees all client updates; follows the protocol | Learn per-depot information (Krum reveals the selected client) |
| A4 | Network adversary | Delay, drop, partition between containers | Degrade liveness/latency |

Out of model: endorsement collusion at or above threshold; compromise of Org2's signing key; physical attacks; sensor spoofing upstream of the telemetry window (this is the *detection task*, not an attack on the audit layer).

## 3. Assumptions

- **(H)** $H$ is collision resistant.
- **(S)** Fabric identities sign with an EUF-CMA scheme; MSP certificates are not compromised beyond the stated coalition.
- **(E)** For a policy requiring $t$ distinct organisations, at most $t-1$ of them collude.
- **(O)** Ordering is crash-fault tolerant (Raft) with honest orderers, or SmartBFT with fewer than one third Byzantine orderers. Committed blocks are final and identical at all honest peers.
- **(D) Determinism.** Fixed `libHash` (wheel set from `requirements-lock.txt`, Docker digest), single-threaded float64 BLAS, quantisation $10^{-6}$, seed rule above. RAP measures **(D)** (E2); it does not assume it holds everywhere.
- **(C)** CAS availability is **not** assumed. Unavailability is detected (RAP verdict `unavailable`), not prevented.

## 4. Properties (LaTeX)

```latex
\paragraph{Notation.} A bundle is $\mathsf{b}=(x_t,\theta,\mathsf{cfg},B,\phi_t,p_t)$.
$\mathsf{Rec}_L(\mathsf{b})=(h_{\mathrm{win}},h_\theta,\mathsf{cfgId},h_B,h_\phi,q(p_t))$, where $h_\theta$ is
read from $\mathsf{ModelRegistry}$ in ledger state $L$ at the record's block height and
$\mathsf{cfgId}=H(\texttt{cfg}\,\|\,\mathsf{canon}(\mathsf{cfg}))$.

\begin{definition}[P1 Binding]\label{def:binding}
EBAR is \emph{binding} if for every PPT $\mathcal{A}$,
$\Pr[(\mathsf{b},\mathsf{b}')\leftarrow\mathcal{A}(1^\lambda):\ \mathsf{canon}(\mathsf{b})\neq\mathsf{canon}(\mathsf{b}')
\wedge \mathsf{Rec}_L(\mathsf{b})=\mathsf{Rec}_L(\mathsf{b}')]\le\mathsf{negl}(\lambda)$.
\end{definition}

\begin{theorem}[Binding]\label{thm:binding}
Under (H), any $\mathcal{A}$ that breaks P1 with probability $\epsilon$ yields a collision finder for $H$ with
probability $\epsilon$ and the same running time up to $O(|\mathsf{b}|)$.
\end{theorem}
\begin{proof}[Sketch]
If $\mathsf{canon}(\mathsf{b})\neq\mathsf{canon}(\mathsf{b}')$ they differ in at least one of the five hashed components
or in $q(p_t)$. The latter is stored in clear, so equal records rule it out. The reduction holds both bundles,
finds a differing hashed component $c$ (no guessing), and outputs
$(\texttt{tag}_c\|\mathsf{canon}(c),\ \texttt{tag}_c\|\mathsf{canon}(c'))$, which is a collision because the digests are equal.
\end{proof}
% [CP1] A_Research_Plan §4.5 states advantage >= eps/6 via guessing; guessing is unnecessary, so the bound is tight (eps).
% Binding is up to quantisation: bundles equal after canon() are, by design, the same bundle.

\begin{definition}[P2 Atomicity]\label{def:atomicity}
For every committed key $(\texttt{ebar},u,\mathit{ctr})$, all EBAR fields were written by one valid transaction
whose read set contained the referenced $\mathsf{ModelRegistry}$ and $\mathsf{ExplainerRegistry}$ entries at the
versions checked; no ledger state exposes $q(p_t)$ without $h_\phi$, $h_{\mathrm{win}}$, $\mathsf{modelId}$ and $\mathsf{cfgId}$.
\end{definition}
\begin{proposition}[Atomicity]
Under (O), P2 holds because Fabric applies a valid transaction's write set entirely or not at all, and MVCC
validation invalidates a transaction whose read-set versions changed before commit.
\end{proposition}

\begin{theorem}[P3 Registry consistency]\label{thm:registry}
Under (S) and (E), no coalition of fewer than $t$ organisations can commit an EBAR whose $\mathsf{modelId}$ is not
the active registered model, or whose $\mathsf{cfgId}$ is absent from, expired in, or inconsistent (in $h_B$) with
$\mathsf{ExplainerRegistry}$ at the record's block height, except with negligible probability.
\end{theorem}
\begin{proof}[Sketch]
Valid EBARs need endorsements satisfying the policy; honest endorsers run the chaincode checks of \S1.2. Forging a
missing endorsement breaks EUF-CMA. $\mathsf{RegisterExplainerConfig}$ checks the creator MSP, so only Org2 can create
$\mathsf{cfgId}$ entries.
\end{proof}

\begin{theorem}[P4 Replay soundness and completeness]\label{thm:rap}
\emph{Completeness:} under (D), RAP accepts every honestly produced record whose bundle is available.
\emph{Soundness:} under (H), RAP rejects every record whose served bundle differs from the committed one in any
bound component, except with probability at most $\mathsf{Adv}^{\mathrm{cr}}_H$.
\end{theorem}
% RAP cannot tell tampering from a violation of (D): a mismatch in p or phi with all hashes matching is
% reported as non-determinism; a hash mismatch is reported as tamper.

\begin{proposition}[P5 Omission evidence]
If chaincode enforces $\mathit{ctr}=\mathit{lastCtr}[u]+1$ and a dispatch manifest (expected windows per mission)
is committed before dispatch, then suppressing any decision record for a dispatched UAV yields a counter gap
(impossible to commit) or a manifest shortfall (detectable at mission close).
\end{proposition}

\paragraph{Non-properties.} EBAR does not prove that $x_t$ reflects the physical world, nor that $\phi_t$ is the
``true'' reason for $p_t$, nor that the model is fair or accurate. It proves that $p_t$ and $\phi_t$ were produced
from registered artefacts by the registered procedure, and that nothing was substituted afterwards.
It does not provide liveness under A4, confidentiality against A3, or protection when endorsement collusion
reaches the policy threshold.
```

## 5. Residual freedom of A1 (what E1 measures)

| Operator choice | v1 (CSDE: `H(φ)` only) | EBAR | Residual |
|---|---|---|---|
| Background set | free | pinned by `hBg` in registry | none (unless several approved configs share a window) |
| Seed / permutations | free | pinned by `seed_t` | none |
| Sample count M, method | free | pinned by `cfgId` | choice among **concurrently valid** approved configs |
| Model | free | registered + active **[CP1]** | none with the active-model rule; choice among registered models without it |
| Commit or skip a window | free | strict counter + manifest | detectable (P5) |
| Window boundaries / input | free | `hWin` binds content, not the segmentation rule | **open**: needs the windowing rule in the registry (proposed for P04) |

Atomic score+explanation commit (Wang 2026) corresponds to the v1 column. Shopping happens before the commit, so atomicity alone does not restrict it.

## 6. Mapping to experiments

P1/P4 → RAP unit tests (P04) and E2 (cross-environment determinism) · P2/P3 → chaincode tests (P05) · A1 residuals → E1 (P06) · A2 → E3–E5 · A3 → E9 (randomised top-m Krum) · A4 → E8 (netem/partitions).

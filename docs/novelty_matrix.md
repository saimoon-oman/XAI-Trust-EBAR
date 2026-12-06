# Novelty Matrix and Locked Claim (P01)

Prepared 2026-12-01 for CP1. Status: **APPROVED at CP1 (2026-12-01): REFRAME; locked claim approved. Condition lifted 2026-12-03: Ajakwe & Kim (ICTC 2025) read in full; claim unchanged.**

## How each source was read

| # | Work | Copy read | Page convention |
|---|---|---|---|
| 1 | Wang 2026, arXiv 2604.22096v1 | arXiv HTML, full text | HTML has no pages: section only |
| 2 | Yadav et al., ExpProof, ICML 2025 | arXiv 2502.03773v4 PDF (29 May 2025), full text | PDF page |
| 3 | Atmoko et al., FedXChain, ETASR 16(2) 2026 | publisher PDF (CC BY 4.0), full text | journal page (33292–33301) |
| 4 | Sachan & Fickett, DeFi TrustBoost, arXiv 2512.00142v1 | arXiv PDF, full text | preprint page |
| 5 | Ali & Khan, SkyTrust, arXiv 2508.18735v1 | arXiv HTML, full text | HTML has no pages: section only |
| 6 | Laberge et al., Fool SHAP, ICLR 2023 | arXiv 2205.15419v3 PDF, full text | PDF page |
| 7 | Shejwalkar & Houmansadr, NDSS 2021 | NDSS proceedings PDF, full text | PDF page |
| 8 | Golam et al., BUS-health, BRA 7 (2026) 100341 | local copy in `Base Paper/`, full text | article page |

Full text for papers 1 and 5 was read through a web-fetch reader that returned verbatim quotes with section headings. Papers 2–4 and 6–8 were read from extracted PDF text. Every row below has a citation, so no "could not access" note was needed for the eight required works.

## Matrix: the eight required works

Abbreviations: **Bind** = whether on-chain records are bound to (M)odel, (I)nput instance, explainer (C)onfig, (B)ackground set, FL (R)ound. ✓ yes · ◐ partial · ✗ no · n/a not applicable.

### 1. Wang 2026, "Who Audits the Auditor? Tamper-Proof Fraud Detection with Blockchain-Anchored Explainable ML" (arXiv 2604.22096v1, cs.CR, 23 Apr 2026)
| Question | Answer | Where |
|---|---|---|
| On-chain fields | Request details, fraud score, top-5 SHAP features, approval decisions, workflow state (Created … Cancelled) | §IV-C steps 3–7; §IV-A Principle 2; §IV-D |
| Bind M / I / C / B / R | M ✗ (model hash proposed only as future mitigation, §VI-C "Model Attestation") · I ◐ ("request details", no input hash) · C ✗ · B ✗ · R n/a (no FL) | §IV-C, §VI-C |
| Registry enforced by contract? | ✗. Contract checks budget constraints only; "registered" model appears only in the proposed §VI-C attestation | §IV-C step 4; §VI-C |
| Replay / verification protocol | ✗ recomputation. Auditors inspect stored values; external nodes "could independently verify the complete transaction history" | §V-E; §V-G |
| Adversary evaluated | Insider who can edit DB/app logs but not consensus or contracts; one qualitative insider case study; compromised inference server discussed, not evaluated; no adversarial examples, no Byzantine clients | §VI-B; §VI-C; §V-E; §VI-D |
| UAV domain | ✗ (enterprise payment fraud) | Abstract |
| Real data | ✓ Kaggle credit-card fraud (284,807 tx) + 10k synthetic enterprise payments | §V-A |
| Note | Names **"explanation shopping"** and claims atomic score+SHAP+decision commit prevents it (§IV-A Principle 2). No "first" claim. Platforms: 3-node Quorum prototype; Polygon for cost figures. | §IV-A; §V-C/D/G |

### 2. Yadav, Laufer, Boneh, Chaudhuri, "ExpProof: Operationalizing Explanations for Confidential Models with ZKPs", ICML 2025, PMLR 267:70183–70204
| Question | Answer | Where |
|---|---|---|
| On-chain fields | No blockchain. Public **commitments** to model weights (KZG) and optionally to LIME parameters | §1 p.2; §5 "Commitment Phase" p.5; §6 p.6 |
| Bind M / I / C / B / R | M ✓ (weight commitment) · I ✓ (proof is per query) · C ◐ (LIME params committed *or* public) · B n/a (LIME samples a neighbourhood; randomness fixed by Poseidon keyed with r_p+r_v) · R n/a | §5 p.5 |
| Registry enforced? | ✗ registry. **Threat model assumes LIME parameters "are public and are assumed to be set honestly"** | §3 "Threat Model" p.3 |
| Replay / verification protocol | ✓ ZK proof that LIME ran correctly on the committed model; costs ≤ ~1.5 min proving, ≤ ~0.12 s verifying, ≤ ~13 KB per proof (NN, standard LIME) | §5 p.5; §6 p.7 (Fig. 3) |
| Adversary evaluated | Malicious model owner who changes predictions, swaps model or corrupts the explanation algorithm; model-training manipulation explicitly out of scope; no formal game in the main text (desiderata 1–4) | §3 p.3; §7 p.9 |
| UAV domain | ✗ (credit/fairness) | §6 p.6 |
| Real data | ✓ Adult, Credit, German Credit | §6 p.6 |
| Note | Claims "the first work that identifies the need for proving explanations and provides ZKP based solutions" | §8 p.9 |

### 3. Atmoko et al., "FedXChain: Explainable Federated Learning with Adaptive Trust Scoring and Blockchain-Based Audit Trails", ETASR 16(2):33292–33301, 2026, doi:10.48084/etasr.15817
| Question | Answer | Where |
|---|---|---|
| On-chain fields | Per-round chained hash g_t = SHA256(w(t) ‖ s_global(t) ‖ {NSDS_i} ‖ {trust_i} ‖ g_{t−1}); global SHAP vector "stored on-chain as a hash" | §III-B p.33294; §III-F p.33294; Alg. 1 line 16 p.33295 |
| Bind M / I / C / B / R | M ✓ (w(t) in round hash) · I ✗ (global SHAP, no per-decision record) · C ✗ · B ✗ · R ✓ (hash chain per round) | §III-F p.33294 |
| Registry enforced? | ✗ | §III, §IV-D p.33295 |
| Replay / verification protocol | ◐ "Participants can verify integrity by recomputing hashes and checking chain consistency": re-hashing, not re-running SHAP | §III-F p.33294 |
| Adversary evaluated | None. Byzantine robustness is future work ("A future study is planned for integration with Byzantine-robust aggregation techniques") | §VI-B.2 p.33299 |
| UAV domain | ✗ (medical) | Abstract p.33292 |
| Real data | ✓ Wisconsin Breast Cancer (569) + synthetic make_classification (1000×20) | §IV-A p.33295 |
| Note | Hardhat 2.19 / Solidity 0.8.20 simulation; claims to "uniquely combine blockchain auditability with trust-weighted explainability aggregation" | §IV-D p.33295; §I p.33293 |

### 4. Sachan & Fickett, "DeFi TrustBoost: Blockchain and AI for Trustworthy Decentralized Financial Decisions", arXiv 2512.00142v1 (28 Nov 2025)
| Question | Answer | Where |
|---|---|---|
| On-chain fields | Expert consents; hashed personal ID; hashed XAI model configuration (hyper-parameters + parameters); hashed explanation file; formally D_β = (ID_x, DTM, H_E) | Table 2 p.8; Eq. (1) p.8; p.14 |
| Bind M / I / C / B / R | M ◐ (hashed model config stored, but the decision record (Eq. 1) does not reference it) · I ◐ (customer ID, not input hash) · C ✗ · B ✗ · R n/a | Eq. (1) p.8; Table 2 p.8 |
| Registry enforced? | ✗ | §2.3–2.4 pp.7–9 |
| Replay / verification protocol | ◐ Re-hash of decrypted explanation vs on-chain H_E; tamper if triple missing or hash differs | Eq. (2) p.9; §3.1 p.13 |
| Adversary evaluated | Random alteration of 2–20% of off-chain files; adversarial attacks motivated only informally | §3.1 p.13; §1(c) p.3 |
| UAV domain | ✗ (small-business lending) | Abstract p.2 |
| Real data | ◐ 1,888 loan samples (source not named) | §3.2 p.14 |
| Note | Fabric 1.4 and Ethereum; 4 orgs; LRP/LIME/SHAP explanations stored as PNG hashes; no FL | Table 4 p.13; §3.2 p.14 |

### 5. Ali & Khan, "SkyTrust: Blockchain-Enhanced UAV Security for NTNs with Dynamic Trust and Energy-Aware Consensus", arXiv 2508.18735v1 (eess.SP, 26 Aug 2025)
| Question | Answer | Where |
|---|---|---|
| On-chain fields | Not enumerated. "distributed trust activity ledger"; "model parameters θi are shared via the blockchain" | §II-A |
| Bind M / I / C / B / R | M ✗ · I ✗ · C n/a (no XAI) · B n/a · R ◐ (iterates T rounds; no round-level record) | §II-A; §II-B |
| Registry enforced? | ✗ ("Aggregation rules of FL and access trust policy are enforced via smart contracts"; no validation logic given) | §II-A |
| Replay / verification protocol | ✗ | all sections |
| Adversary evaluated | Generic "rogue UAV nodes"; no Byzantine/poisoning evaluation; trust-weighted averaging; no formal analysis | §I; §II; §III-C; §IV-B |
| UAV domain | ✓ (UAV non-terrestrial networks) | §II |
| Real data | ✗ NS-3 simulation (50 UAVs) + Caliper | §IV |
| Note | Hyperledger Fabric + TensorFlow Federated, logistic regression. Reported numbers are single values with no variance. No "first" claim | Abstract; §II-A; §IV |

### 6. Laberge, Aïvodji, Hara, Marchand, Khomh, "Fool SHAP with Stealthily Biased Sampling", ICLR 2023 (arXiv 2205.15419v3)
| Question | Answer | Where |
|---|---|---|
| On-chain fields | None (no ledger) | whole paper |
| What is manipulated | **The background sample only**. The model is left intact; non-uniform weights on background points are chosen to shrink the sensitive-feature attribution while keeping the Wasserstein distance small | Abstract p.1; §4.1 p.5 |
| Registry / binding | ✗. The company chooses which subsets S0, S1 to give the auditor | §3 pp.4–5 |
| Replay / verification | Auditor holds f(D0), f(D1) and runs KS + Wald tests on the provided subsets (Alg. 2); detector calibrated (FPR ≈ 4–5%, Table 1) | §4.2 pp.5–6; §5.3 p.8 |
| Adversary evaluated | Model owner vs fairness auditor; median amplitude reduction ~90% (COMPAS, Marketing), ~50% (Adult, Communities); "the audit was consistently unable to detect the fraud" | §3; §5.4 p.9 |
| UAV domain | ✗ (fairness audit); conclusion names "safety and security" as future targets | §6 p.9 |
| Real data | ✓ COMPAS, Adult, Marketing, Communities & Crime | §5.2 p.8 |
| Note | Claims "the first negative answer" to whether SHAP attributions can be valid evidence of fairness | §1 p.2 |

### 7. Shejwalkar & Houmansadr, "Manipulating the Byzantine: Optimizing Model Poisoning Attacks and Defenses for Federated Learning", NDSS 2021, doi:10.14722/ndss.2021.24498
| Question | Answer | Where |
|---|---|---|
| On-chain fields | None (no ledger) | whole paper |
| Bind / registry / replay | n/a | — |
| Adversary evaluated | Untargeted poisoning, m/n < 0.5; four knowledge levels (agr-updates, agr-only, updates-only, agnostic); AGR-tailored + AGR-agnostic **Min-Max / Min-Sum** attacks; DnC defence | §III, Table I p.4; §IV; §VII p.13 |
| UAV domain | ✗ | — |
| Real data | ✓ CIFAR10, MNIST, Purchase, FEMNIST | §V-A p.7 |
| Note | Source of our adaptive attacks (C4). Not a competitor on the ledger side | — |

### 8. Golam, Rahaman, Subhan, Kim, Lee, "BUS-health: Blockchain and UAV-integrated smart medical supplies", BRA 7 (2026) 100341, doi:10.1016/j.bcra.2025.100341 (base paper)
| Question | Answer | Where |
|---|---|---|
| On-chain fields | Registered entities (UAVs, drugstores, users, patients, providers); delivery-area trust token data; orders, status, payments; IPFS for delivery coordinates/keys | §2.1 p.4; §2.3.1 p.5; §2.5 p.7; §3.1 p.9 |
| Bind M / I / C / B / R | n/a: **no learned model** (the UAV "credit score" is a weighted sum of hardware specs, Eq. 3) | §2.3.2 p.5 |
| Registry enforced? | ◐ **entity** registry: signatures are checked against "a predefined list of authorized entities stored on the blockchain" (α-hash Bloom filter, then signature). No model/explainer registry | §2.3.3 p.6 |
| Replay / verification | ✗ (identity verification only) | §2.3.3 p.6 |
| Adversary evaluated | Unauthorized/malicious devices; Bloom-filter false-detection rate (≈0.02 at α=3) in a 100-device simulation | §3 p.8 (Fig. 5) |
| UAV domain | ✓ (medical supply delivery) | Abstract p.1 |
| Real data | ✗ (simulation; Remix IDE contract tests) | §3; §3.1 p.9 |
| Note | Ethereum/Solidity (Remix). No ML, no FL, no XAI. **I did not find an "atomic-commit" pattern** in BUS-health, although the CSDE paper says its contract "extends its atomic-commit pattern". Check that sentence before reusing it. | §2.5 p.7; §3.1 p.9 |

## Additional works found in P01.2 (overlap ≥ 2 of {UAV, Byzantine FL, explanation integrity, ledger-bound ML records})

| Work | Overlaps | What it has | What it lacks vs. our claim | Read |
|---|---|---|---|---|
| **Ajakwe & Kim**, "Federated Learning and Lightweight Blockchain for Resilient UAV Communication Against PNT and Model Poisoning Attacks", ICTC 2025, pp.1260–1265, doi:10.1109/ICTC66702.2025.11388093 | UAV · Byzantine FL · ledger-bound ML records (no XAI in the full text) | HFL (MLP 256-128-64-32, SCAFFOLD vs FedAvg) + DAG ledger on ROS 2 / micro-ROS; update clipping (eq. 3), ledger admissibility (signature, norm ≤ C_max; eq. 6), ledger-tracked reputation r ← (1−ρ)r + ρ·1{accepted, non-outlier} (eq. 7–8), PNT-trust × reputation × quality weights (eq. 9) with median / trimmed mean / Krum (eq. 10); model updates off-chain, referenced by SHA-256 CID and Ed25519-signed (§III-B); GNSS-spoofing data (Aissou et al., IEEE DataPort, 158,170 samples, 13 features, 3 spoofing levels; 70/20/10 split): accuracy 81.5 % SCAFFOLD vs 52.5 % FedAvg vs 67.0 % centralised; DAG latency 0.85 s; 25 MB/round saving | No per-decision record binding score to model, input, explainer config and background; no model or explainer registry enforced by contract; no replay protocol; no explanations at all; no named poisoning attacks (no ALIE/IPM/Min-Max), no attack-fraction sweep; single dataset; no seeds, CIs or tests; no Fabric; ledger latency from their DAG, not a BFT/CFT comparison | **Full text read 2026-12-03** (`Base Paper/ICTC2025.pdf`, 6 pp.) |
| **Bhardwaj & Sumangali**, "An explainable federated blockchain framework with privacy-preserving AI optimization for securing healthcare data", Sci. Rep. 15:21799 (2025), doi:10.1038/s41598-025-04083-4 | Byzantine FL · ledger-bound ML records · (explanation logging) | Hashes of SHAP top-k summaries + local model parameters + model version, node ID, date on a permissioned chain, "linked to a specific model update transaction"; contract accepts updates only if accuracy > threshold; colluding attackers who "know the aggregation rules"; noise, label-flip, STAT-OPT, DYN-OPT attacks | Healthcare, not UAV; no per-decision record; no binding of background/config/seed; no explainer registry; no replay; no explanation-manipulation study; data "available on request" | Full text (Europe PMC PMC12215731); sections "Blockchain validation and smart contract deployment", "Attacker model", "Results and discussion" |
| **Alkafaween, Moshref, Dmour**, "A Trust-Aware Explainable AI Framework for Mental Health Classification Using SHAP and Permissioned Blockchain", Electronics 15(9):1965 (2026), doi:10.3390/electronics15091965 | ledger-bound ML records · explanation integrity | On-chain H_total, IPFS CIDs, timestamp, **model version**, case ID (permissioned Ethereum); "independent hash recomputation and deterministic validation" | No model hash, input hash, config/seed/background binding, registry, re-execution, adversary or FL | Full text §1–4.3 verbatim (web reader); §3.7.1–3.7.3 |
| **Jedrzejczak et al.**, "Receiver-Domain Behavioral Probing for Backdoor-Resilient Federated GPS Spoofing Detection in UAV Networks", arXiv 2610.10360v2 (Oct 2026) | UAV · Byzantine FL | 2/10 colluding clients (poison + scale + inflate reported accuracy); behavioural probing beats Multi-Krum when f exceeds its tolerance; "public single-receiver dataset" | No ledger, no XAI integrity. **Possibly the same Mendeley GPS-spoofing data we use (D3): check before P02** | Abstract only (arXiv API) |
| *(screened, < 2 overlaps, cite as related)* ExplainGuard arXiv 2608.21803 (zero-trust explanation integrity, model-substitution fingerprint; no ledger); Crushing the Evidence arXiv 2608.00566 and TIRA arXiv 2606.22858 (new SHAP-fooling attacks); SlideChain arXiv 2512.21684 (EVM registration of VLM outputs + "deterministic reproducibility"; not ML decision records); ZTA-FL arXiv 2512.23809 (SHAP-weighted Byzantine detection, IIoT); FAPL-DM-BC arXiv 2501.01063 and Axon et al. arXiv 2304.14095 (FL+blockchain+XAI position/framework papers; IoV and air-traffic) | — | — | — | Abstracts (arXiv API / web search) |

## P01.2 Search log

**Deviation.** The search strings S1–S9 from the user's `XAI-Trust_Journal_Extension_Research_Work_Plan.docx` §2.3 were not available (the file is not in the repo). Claude Code wrote S1–S9 below from the claim's components. The user may replace them at CP1 and the search can be rerun with `tools/novelty_arxiv_search.py`.

**arXiv API** (export.arxiv.org, run 2026-12-01; title/abstract fields; window = submittedDate 2026-11-22 to 2026-12-01). Raw output: `docs/novelty_search/arxiv_api_2026-12-01.json`.

| ID | Query (arXiv syntax) | Hits, all dates | Hits, window |
|---|---|---|---|
| S1 | UAV AND federated AND (Byzantine OR poisoning) | 5 | 0 |
| S2 | UAV AND blockchain AND (explainable OR SHAP) | 0 | 0 |
| S3 | (UAV OR drone) AND "Hyperledger Fabric" AND (anomaly OR attack OR trust) | 2 | 0 |
| S4 | SHAP AND (manipulation OR fool OR "cherry-picking") AND (audit OR verifiable) | 5 | 0 |
| S5 | blockchain AND (SHAP OR "explainable AI") AND (audit OR provenance) | 5 | 0 |
| S6 | "verifiable explanations" OR "explanation integrity" OR "proof of explanation" OR "explanation provenance" | 34 | 1 (2611.38190, RAG explanation verification: no ledger, no UAV → excluded) |
| S7 | federated AND blockchain AND (registry OR provenance) AND (explainable OR SHAP) | 2 | 0 |
| S8 | (replay OR reproducible OR deterministic) AND (explanation OR inference) AND (blockchain OR ledger) AND audit | 12 | 0 |
| S9 | (UAV OR drone) AND (medical OR healthcare) AND blockchain AND (federated OR "machine learning") | 4 | 0 |

Limits: the arXiv API matched title/abstract only (Wang 2604.22096 does not match S5 on its abstract), so this sweep checks for recent overlap but is not an exhaustive census.

**Web search** (2026-12-01; general web search tool, not Google Scholar directly; the tool returns ~10 results per query, so its "hit counts" mean results shown, not corpus totals):

| Query | Results shown | New relevant leads |
|---|---|---|
| UAV drone federated learning Byzantine blockchain explainable SHAP audit 2026 | 10 | Ajakwe & Kim ICTC 2025; ZTA-FL 2512.23809 |
| blockchain verifiable explanation record model registry SHAP background dataset hash replay audit 2026 | 9 | Bhardwaj & Sumangali Sci. Rep. 2025; Alkafaween et al. Electronics 2026; arXiv 2609.28581 (hash-chain vs replay in RL auditing; not read) |
| "explanation shopping" OR "explanation manipulation" blockchain ledger commitment SHAP background data defense | 10 | none beyond Fool SHAP / known defences |
| medical drone delivery UAV attack detection federated learning Hyperledger Fabric explainable trust score 2026 | 10 | Cheema et al. 2022 (blockchain medical-drone delivery + ML IDS; not ≥2 overlaps by our rule) |
| exact-title lookups (Ajakwe & Kim; hierarchical-FL UAV smart-city paper) | 9 / 10 | venue/DOI via Crossref; the smart-city paper has only a TRID record with no full text (UAV + Byzantine FL, no ledger) |

**Window result:** nothing newer than 22 Nov 2026 overlaps on ≥ 2 axes.

## P01.3 Decision

Rule (P01.3): **GO** if no paper combines registry-enforced evidence binding + replay protocol + UAV domain + adversarial-client evaluation; **REFRAME** if some paper has evidence binding in another domain; **STOP** if a UAV paper has all of it.

- **STOP: not triggered.** The only UAV papers with a ledger (SkyTrust, BUS-health, Ajakwe & Kim) have no per-decision evidence binding, no model/explainer registry and no replay protocol (Ajakwe & Kim confirmed from the full text on 2026-12-03).
- **GO condition: holds.** No paper has all four.
- **REFRAME condition: also holds.** Evidence binding exists in other domains: ExpProof binds model + LIME parameters via commitments and verifies by ZK proof (credit); Bhardwaj & Sumangali hash SHAP summaries with model parameters per update and evaluate adaptive poisoning (healthcare); Wang commits score + SHAP atomically and names "explanation shopping" (fraud); Alkafaween et al. bind SHAP hashes to a model version (mental health).

**Recommendation: REFRAME** (as the rule says: keep C1–C3 and sharpen the differentiation). Three points change from `A_Research_Plan.md` §2.2:
1. Do **not** present the "explanation shopping" concept or the atomic score+explanation commit as ours. Credit Wang 2026 for both. Our contribution is to show that atomic commit alone does not stop shopping *before* commit (the operator explains many times and commits the best one), and that registry-pinned config/background plus the seed rule does.
2. Present ExpProof as the cryptographic reference point. Its threat model *assumes* explainer parameters are set honestly (§3 p.3); EBAR's regulator-controlled `ExplainerRegistry` is exactly the governance for that assumption. We are the cheap, replay-based alternative and we measure the cost.
3. Do not claim we are the first to combine FL + blockchain + SHAP + adaptive poisoning: Bhardwaj & Sumangali 2025 do it in healthcare.

**Open risk before the claim is final:** ~~the full text of Ajakwe & Kim was not readable.~~ **Resolved 2026-12-03:** the user supplied the PDF; read in full (see the row above and "P11.8" below). The locked claim holds unchanged; the condition is lifted.

## Locked claim

*(Locked: approved by the user at CP1 on 2026-12-01; data clause amended with user approval on 2026-12-01 during P02 after the D1 inventory. Any dataset whose phase fails is removed from the sentence.)*

> To our knowledge, this is the first **UAV** attack-risk scoring system in which **every on-chain decision record** is bound to a **ledger-registered** model, input window, federated-learning round, **regulator-approved explainer configuration and background set**. Chaincode rejects records that reference unregistered artefacts, and a third party can **replay** the score and explanation deterministically. We evaluate the system against **explanation-shopping operators** who choose among backgrounds, seeds, models and explainers before committing, and against adaptive Byzantine depots, on real-flight telemetry (attacks: D1; faults and anomalies: UAV-SEAD, RflyMAD, ALFA) and PX4-simulated telemetry.

Wording rules for the manuscript:
- "first" appears only in the sentence above, with all of its qualifiers: "to our knowledge", "UAV", "every on-chain decision record", "ledger-registered … approved explainer configuration and background set", "chaincode rejects", "replay".
- Write "replay deterministically". Write "bit-exactly" only for the environments where E2 measures it, quoting the measured rate.
- Write "attack-risk score p" (trust s = 1 − p) and "single-host Docker emulation of a three-organisation network" (CLAUDE.md §1.8).

### Not first at
We do **not** claim to be first at any of the following:
1. Storing ML predictions and explanations (or their hashes) on a blockchain: Wang 2026; Sachan & Fickett 2025; Atmoko et al. 2026; Bhardwaj & Sumangali 2025; Alkafaween et al. 2026.
2. Committing score and explanation atomically, or naming "explanation shopping": Wang 2026 §IV-A.
3. Verifiable explanations or binding explanations to a committed model: Yadav et al. 2025 (ExpProof).
4. Manipulating SHAP through the background set: Laberge et al. 2023.
5. Combining FL + blockchain + SHAP with adaptive/colluding poisoning attacks: Bhardwaj & Sumangali 2025.
6. Blockchain + federated learning for UAVs, or UAV trust on Hyperledger Fabric: SkyTrust 2025; Ajakwe & Kim 2025.
7. Byzantine-robust or backdoor-resilient FL for UAV GPS-spoofing detection: Ajakwe & Kim 2025; Jedrzejczak et al. 2026.
8. Blockchain for UAV medical delivery, or on-chain entity registries for UAVs: Golam et al. 2026 (BUS-health).
9. Adaptive model-poisoning attacks (Min-Max/Min-Sum): Shejwalkar & Houmansadr 2021.
10. Hash-anchored provenance with deterministic re-runs of model outputs: SlideChain (arXiv 2512.21684), in a non-decision, educational setting.
11. Ledger-tracked client reputation that down-weights or gates updates in UAV federated learning, update clipping with ledger admissibility, or off-chain model updates referenced by SHA-256 content identifiers: Ajakwe & Kim 2025. Rep-Gated is therefore presented as a *ledger-replayable* variant (the gate is a pure function of committed anomaly scores, so any auditor can recompute every exclusion, and a restarted aggregator reproduces it), not as the first ledger-reputation aggregator, and is compared against our fixed reading of their rule (AK-RepW, X6).
12. Hash-anchoring decision + SHAP records with Merkle batching: Karunarathne 2026 (Ethereum, fraud).

### Citations-to-compare list (must appear in Related Work and the comparison table)
Wang 2026 · Yadav et al. 2025 (ExpProof) · Laberge et al. 2023 · Bhardwaj & Sumangali 2025 · Atmoko et al. 2026 · Alkafaween et al. 2026 · Sachan & Fickett 2025 · Ali & Khan 2025 (SkyTrust) · Ajakwe & Kim 2025 · Jedrzejczak et al. 2026 · Golam et al. 2026 (BUS-health) · Shejwalkar & Houmansadr 2021 · Karunarathne 2026 (JAICN, doi:10.36548/jaicn.2026.4.002; found in P11.5) · related: ExplainGuard (arXiv 2608.21803), Crushing the Evidence (arXiv 2608.00566), TIRA (arXiv 2606.22858), SlideChain (arXiv 2512.21684).

Re-check: rerun `tools/novelty_arxiv_search.py` in Week 10 (A §10 risk register).

## P11.5 Novelty re-check (2026-12-03)

**arXiv API**, same S1-S9 as P01.2 (`tools/novelty_arxiv_search.py`, window now set by `NOVELTY_WINDOW`),
window submittedDate 2026-12-01 to 2026-12-03. Raw output: `docs/novelty_search/arxiv_api_2026-12-03.json`.
All-time totals are unchanged from 2026-12-01 (S1 5, S2 0, S3 2, S4 5, S5 5, S6 34, S7 2, S8 12, S9 4); window hits 0 for
every string.

**Web search** (2026-12-03, general web search tool, extended mode, ~10 results shown per query):

| Query | Results shown | New relevant leads |
|---|---|---|
| UAV federated learning Byzantine blockchain explainable audit record replay verification December 2026 | 10 | none new (BRFL-style UAV FL + ledger auditing without XAI integrity; older surveys) |
| blockchain-anchored explanation SHAP registry "explanation shopping" OR "explanation manipulation" auditor replay 2026 | 9 | **Karunarathne 2026** (below); arXiv 2608.30519 (agentic finance, replay of pinned policy; not ML explanations); arXiv 2609.04017 (agent-process evidence anchoring) |

**New work with ≥ 2 overlaps (ledger-bound ML records · explanation integrity):**

| Work | Overlap | What it does | What it does not do (as far as the abstract states) | Read |
|---|---|---|---|---|
| K. Karunarathne, "A Two-Tier Blockchain Architecture for Verifiable Explainable-AI Audit Trails: Individual and Merkle-Batched Commitment of SHAP-Based Fraud-Detection Decisions", J. Artificial Intelligence and Capsule Networks 8(4):299-323, published 13 Oct 2026, doi:10.36548/jaicn.2026.4.002 | ledger-bound ML records · explanation integrity | SHA-256 of a canonical decision + SHAP record committed on an Ethereum-compatible ledger, record off-chain; individual vs Merkle-batched commitment (gas -91.6 % at 10 to -99.98 % at 5,000 records); tamper detection of altered records 100 %; LightGBM + TreeExplainer on IEEE-CIS fraud | no model/explainer registry, no background-set or seed binding, no recompute/replay protocol, no explanation-shopping attacks, no FL/Byzantine clients, no UAV, not Fabric (none stated in the abstract) | Abstract + journal metadata; PDF body not machine-readable here (embedded glyph encoding), so methods are **unverified** |

**Effect on the locked claim:** none. Karunarathne 2026 is a second instance (with Wang 2026) of hash-anchoring a decision
plus its SHAP explanation; it strengthens the "not first at: anchoring explanations on a ledger" item and must be cited
in Related Work and in the comparison table next to Wang 2026, with batching compared to our BatchAnchor (E7: 32 records
per transaction). The claim stays scoped to registry-enforced binding of model, explainer configuration, background set
and seed + deterministic replay + the explanation-shopping study + the UAV federated setting. Decision **REFRAME stands**.


## P11.8 Ajakwe & Kim (ICTC 2025): full-text reading and consequences (2026-12-03)

**What they have that overlaps us:** UAV + Byzantine-robust FL + a ledger that records admissibility and reputation;
clipping; reputation-weighted aggregation; signed, content-addressed (SHA-256 CID) off-chain model updates; a
GNSS-spoofing dataset by the same group (Aissou et al.) as our D3.

**What they do not have (confirmed in the full text):** per-decision audit records binding score, input window, model,
explainer configuration and background set; any explanation (the paper has no XAI); contract-enforced model or
explainer registries; a replay protocol; explanation-shopping attacks; named adaptive poisoning attacks or an
attacker-fraction sweep; repeated seeds, confidence intervals or tests; a BFT vs CFT ledger comparison or fault injection.

**Decision:** the STOP condition is not triggered; the locked claim stands without change. Consequences for the
manuscript and experiments:
1. "Not first at" items 6, 7 and the new 11 credit them (reputation-weighted, clipped, ledger-admitted aggregation).
2. Baseline: their aggregation rule is added as **AK-RepW** (X6, exploratory, fixed before running in
   `docs/preregistration.md`) on the same E4/E5/X2 cells, so the comparison is seed-paired.
3. Dataset: their GNSS data (IEEE DataPort, doi:10.21227/8x3h-2817) and our D3 (Mendeley, doi:10.17632/z7dj3yyzt8.3)
   come from the same authors and feature design (13 features, 3 spoofing levels) but are different releases; we report
   our D3 numbers next to theirs with the differences stated (metric F1 vs accuracy, flight-level vs random 70/20/10
   split, K = 15 clients, 10 seeds), and do not claim a head-to-head win.
4. Related-work table row: Ajakwe & Kim = UAV ✓, Byzantine FL ✓, ledger ✓, reputation ✓, XAI ✗, registry ✗,
   per-decision binding ✗, replay ✗, adaptive attacks ✗, real BFT ledger ✗.

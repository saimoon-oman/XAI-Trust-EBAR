% A Beginner's Guide to Evidence-Bound Audit Records for UAV Risk Decisions
% Saimoon Al Farshi Oman, Department of Computer Science and Engineering, Bangladesh University of Business and Technology
% Companion to the manuscript "Evidence-bound audit records for federated UAV risk scoring" (under preparation for Blockchain: Research and Applications)

# How to use this guide

This guide explains the whole research project from the ground up. It is written for a reader with a computer-science background who has not worked on blockchains, federated learning or explainable AI before.

You do not need to read the paper first. Each chapter starts with the basic idea and then shows how the project uses it. Chapters 2 to 4 give the background. Chapter 5 states the problem. Chapters 6 and 7 explain the system we built. Chapters 8 and 9 describe the experiments and their results. Chapter 10 lists what the work does not show. Chapter 11 explains how to repeat the work. A glossary is at the end.

> Every number in this guide comes from the project's result files. A script copies the numbers from the same file that the paper uses. No number was typed by hand.

# The story in one page

Imagine a hospital that sends medicines by drone, also called an unmanned aerial vehicle (UAV). Before each flight, and every few seconds during a flight, a computer program checks the drone's sensor data. The program gives an **attack-risk score** p between 0 and 1. A high score means the drone may be under attack, for example by GPS spoofing. If the score is high, the drone is grounded or brought back.

Several organisations take part. The drone operator flies the drones. A regulator (for example a health authority) approves the rules. A hospital receives the deliveries. These organisations do not fully trust each other. If a delivery fails, they may argue about why the drone was or was not grounded.

A shared ledger (a permissioned blockchain) is a common answer. Every decision is written to a ledger that all organisations keep a copy of. Nobody can change a record later.

This project shows that this is not enough. The ledger fixes what was written. It does not fix what was chosen before writing. Explanations of machine-learning scores depend on choices such as a random seed and a reference data set. An operator can try several choices in private and write only the explanation that suits them. We call this **explanation shopping**.

We built **Evidence-Bound Audit Records (EBAR)**. Each record binds the score to the exact model, the exact input data and one explainer setting that the regulator approved in advance. Any organisation can recompute the score and the explanation and check that they match. We measured how much shopping gains with and without EBAR, how fast the ledger is, and how well the federated detector works.

# Background 1: drones, attacks and risk scores

## What the drone measures

A drone's flight controller (we use PX4, a common open-source autopilot) reads many sensors many times per second. Examples are GPS position, speed, altitude, battery state and the motor outputs. We cut this stream into short **windows** of a few seconds. Each window becomes one row of numbers, called a **feature vector**. Each number is a **feature**.

## What can go wrong

- **GPS spoofing:** an attacker sends fake GPS signals, so the drone thinks it is somewhere else.
- **GPS jamming:** an attacker blocks the signal.
- **Sensor faults:** a sensor breaks or drifts.
- **Network intrusions:** an attacker attacks the drone's radio link.

## From features to a score

A **classifier** is a function that maps a feature vector to a class. Our classifier outputs a probability p that the window shows an attack. We call p the attack-risk score and s = 1 − p the trust score. The decision rule is simple: if p ≥ 0.5, the window is **flagged**.

To judge a classifier, we compare its flags with the true labels. **Precision** is the share of flags that were real attacks. **Recall** is the share of real attacks that were flagged. The **F1 score** is the harmonic mean of the two. It is 1 for a perfect detector and 0 for a useless one.

# Background 2: federated learning

## Why not one central model?

Each organisation has its own flight logs. Some data cannot leave the organisation for legal or business reasons. **Federated learning (FL)** trains one shared model without moving the raw data.

## How FedAvg works

1. A server sends the current model to every client (here, 15 delivery depots).
2. Each client trains the model for a short time on its own data.
3. Each client sends back only the updated model weights.
4. The server averages the updates. This is **FedAvg**.
5. The steps repeat for a fixed number of rounds.

The raw flight data never leaves the client. This is called **raw-data locality**. It is not full privacy, because model updates can still leak information. We test one privacy defence, differential privacy, in a supplementary study.

## Byzantine clients and robust aggregation

Some clients may be malicious. They are called **Byzantine** clients. They can send poisoned updates to damage the model. Plain averaging is easy to break: one large poisoned update can move the average far away.

**Robust aggregation rules** try to ignore bad updates. Examples:

- **Krum and Multi-Krum** pick the updates that are closest to most other updates.
- **Coordinate-wise median and trimmed mean** take the median or cut the extreme values in each weight.
- **Bulyan** combines Krum with trimmed mean.
- **Centred clipping** limits how far each update can move the model.

**Adaptive attacks** know the rule and craft updates that pass it. ALIE hides inside the normal spread of benign updates. IPM pushes the update against the true direction. Min-Max and Min-Sum maximise damage while staying close to the benign updates.

We also built **Rep-Gated**, a reputation gate whose every decision can be recomputed from the ledger.

# Background 3: explaining a score

## Why explanations

A score alone does not say why. Operators, regulators and courts want to know which features drove the score. A common answer is **SHAP**, based on Shapley values from game theory.

## Shapley values in one paragraph

Treat each feature as a player in a team. The "team result" is the model's score. A feature's Shapley value is its average extra contribution over all possible orders in which features join the team. Positive values push the score up. Negative values push it down. The feature with the largest absolute value is the **top feature**.

## A worked example (illustrative numbers, not a result)

Take a tiny model with three features: GPS error (G), speed (S) and battery (B). Suppose the model gives these scores
when only some features are known and the others are filled from the background:

| Known features | Score |
|---|---|
| none | 0.10 |
| G | 0.60 |
| S | 0.15 |
| B | 0.10 |
| G, S | 0.70 |
| G, B | 0.60 |
| S, B | 0.15 |
| G, S, B | 0.70 |

There are six orders in which the three features can join. In each order, we note how much the score rises when G
joins. For example, in the order S, G, B the score rises from 0.15 to 0.70 when G joins, so G adds 0.55. Averaging
over all six orders gives G a Shapley value of about 0.53, S about 0.08 and B 0.00. So G is the top feature.

Now suppose an operator swaps the background so that "G unknown" is filled with a high GPS error. Then the score
without G is already high, and G's added value shrinks. The explanation changes although the model and the window did
not. This is the lever that strategy S1 pulls.

## Why explanations involve choices

Computing exact Shapley values is too expensive for many features. So we estimate them.

- A **background set** stands in for "a feature is missing". The explainer replaces missing features with values from these reference rows. A different background gives a different explanation.
- The **sample size M** says how many random coalitions the estimator uses. Small M is fast but noisy.
- A **random seed** fixes the random draws. A different seed gives a slightly different explanation.
- The **method** itself (for example KernelSHAP or a permutation explainer) and its library version also matter.

All these choices are valid. That is exactly what makes shopping possible.

# Background 4: hashes, signatures and blockchains

## Hash functions

A **hash function** such as SHA-256 turns any data into a short fingerprint of 32 bytes. Changing one bit of the input changes the fingerprint completely. It is practically impossible to find two inputs with the same fingerprint. So storing the hash of a file is enough to detect any later change to the file.

## Digital signatures

A **digital signature** proves who created a message. The signer has a private key. Everyone else has the matching public key. We use **Ed25519**, a fast and widely used signature scheme. In our design each drone can sign its own sensor window.

## What a blockchain is

A **blockchain** is a list of blocks. Each block holds transactions and the hash of the previous block. Changing an old block would change its hash, and every later block would no longer match. Many computers keep copies and agree on the order of new blocks. This agreement is called **consensus**.

**Public blockchains** (like Bitcoin) let anyone join. **Permissioned blockchains** admit only known organisations. They are faster and fit a consortium of hospitals, regulators and operators.

## Hyperledger Fabric

We use **Hyperledger Fabric 3.1**, the most widely used permissioned blockchain.

- **Peers** keep the ledger and run smart contracts, which Fabric calls **chaincode**.
- **Orderers** put transactions into blocks in an agreed order.
- **Endorsement:** a client sends a transaction proposal to peers. They run the chaincode and sign the result. An **endorsement policy** says how many organisations must sign. Our default is two of three, written OutOf(2).
- **Execute-order-validate:** peers first execute, orderers then order, and peers finally validate and commit. A transaction can fail at any of these steps.
- **Raft** is a crash-fault-tolerant ordering protocol. It survives nodes that stop, but not nodes that lie.
- **SmartBFT** is a Byzantine-fault-tolerant ordering protocol. With four orderers it survives one orderer that lies. It costs more messages.
- **Block cutting:** an orderer closes a block after 10 transactions or after 2 seconds (the batch timeout), whichever comes first.

## One transaction, step by step

1. The operator's client builds an EBAR record and sends it as a proposal to the peers of two organisations.
2. Each peer runs the chaincode function RecordDecision. The chaincode checks the record format, the registered model,
   the approved configuration, the time window and the counter. If a check fails, the peer returns an error such as
   BAD_COUNTER. If all checks pass, the peer signs the result (the read set and the write set).
3. The client collects two signatures and sends the transaction to the orderers.
4. The orderers agree on the order (Raft or SmartBFT) and cut a block after 10 transactions or 2 seconds.
5. Every peer receives the block, checks the endorsement policy and checks that the data it read has not changed
   since. Only then does it commit the record.
6. The client receives the commit status. The time from step 1 to step 6 is the commit latency that we measure.

## Measuring a ledger

- **Offered load:** how many transactions per second the client tries to send.
- **Throughput:** how many transactions per second actually commit.
- **Latency percentiles:** p50 is the median. p99 is the value that 99% of transactions stay below. A system can have a
  good median and a bad p99.
- **Saturation:** when the offered load is higher than the system can handle, queues grow and latency rises sharply.
- **Latency-bounded rate:** the highest offered load whose p99 latency stays below a bound. We use the 20 s decision
  interval as the bound, because a decision that commits after the next decision is useless.

# The problem: explanation shopping

## A concrete example

An operator's model gives a high risk score for a window. The true top feature, found with a large and careful reference computation, is GPS horizontal error. The operator would prefer the record to show a harmless feature on top, so that the grounding looks like a false alarm. The operator tries 200 backgrounds and seeds in private. One of them puts battery voltage on top. The operator writes that explanation, or its hash, to the ledger. The ledger now faithfully preserves a convenient explanation.

## Four shopping strategies we test

| Strategy | What the operator changes | Real-world meaning |
|---|---|---|
| S1 | the background set | pick reference rows that hide a feature |
| S2 | the seed and the sample size M | re-run the estimator until it looks good |
| S3 | the model | use an older or different model for this one decision |
| S4 | the explainer method | switch between explanation algorithms |

An attack **succeeds** for a window if the true top feature is no longer among the top three features of the recorded explanation. The **honest rate** is how often this happens without any shopping, just from estimation noise.

## Record formats in earlier work

| Format | What is stored | Example systems |
|---|---|---|
| v0 | score only | several UAV and health ledgers |
| v1 | score and the hash of the explanation | fraud-detection and XAI audit ledgers |
| v1.5 | score, hash and a provenance tuple (model and version) | recent provenance systems |
| v2 = EBAR | score bound to the model, signed input, round and one approved explainer configuration with a fixed seed | this work |

None of the earlier formats limits what the operator chooses before the commit.

# Our system: EBAR and RAP

## The three organisations

- **Org1, the operator**, flies the drones and submits decisions.
- **Org2, the regulator**, approves explainer configurations and enrols drone keys.
- **Org3, the hospital**, receives deliveries and audits decisions.

Each organisation runs one peer. Four orderer nodes provide ordering under Raft or SmartBFT.

![fig_architecture.png](System architecture: the edge scorer, the content-addressed store, the Fabric network with three organisations, and the auditors.)

## What one EBAR record contains

| Field | Meaning |
|---|---|
| uavId, ctr | which drone, and a counter that must increase by exactly one per decision |
| tsClient | the time of the decision |
| p_q | the score, rounded to six decimal places |
| hWin | the hash of the input window |
| modelId, round, aggId | the registered model, the federated round and the aggregation rule |
| cfgId, hBg | the approved explainer configuration and its background |
| hPhi | the hash of the explanation |
| hCtx | a hash that ties model, configuration, window and score together |
| casPtr | a pointer to the full data in the store |
| sigDev (optional) | the drone's signature over the window |

The full data (the window, the model weights, the background and the explanation) sits in a **content-addressed store (CAS)**. In a CAS the file name is the hash of the file. So a pointer is also a fingerprint.

## The two registries

- The **model registry** lists every model with its round and aggregation rule. Two organisations must endorse each registration. The chaincode rejects a decision whose model is not the active registered model.
- The **explainer registry** lists approved explainer configurations. Only the regulator can propose one. Each configuration fixes the method, M, the background and the seed rule. It is valid for a stated time interval.

## The seed rule and why it changed

Our first seed rule derived the seed from the configuration, the drone and the counter. A stronger operator found a trick: commit a few harmless "filler" records so that the counter reaches a value with a convenient seed. This worked for {{XnineGOneTenAsr}}% of windows with 10 tries, far above our 10% stop line. We changed the rule. Now the seed comes from the approved configuration alone. The same attack then succeeded no more often than honest noise ({{XninebvGOneThousandAsr}}%).

## The Replay Audit Protocol (RAP)

Any organisation can audit a decision:

1. Read the record from the ledger.
2. Fetch the window, model, background and explanation from the CAS.
3. Check every hash against the record.
4. Recompute the score and the explanation with the approved configuration and seed.
5. Compare them bit by bit with what was recorded.

The verdict is ACCEPT, TAMPER (some stored data does not match its hash), NONDETERMINISM (the recomputation differs) or INVALID (for example an unknown configuration).

![fig_rap_sequence.png](The replay sequence: an auditor reads the record, fetches the objects, checks the hashes and recomputes the score and the explanation.)

## Signed inputs and missing records

- **Signed inputs (X14):** each drone signs (uavId, ctr, time, hWin) with its Ed25519 key. The chaincode checks the signature. Only the regulator can enrol a drone key, and only before the drone's first decision.
- **Dispatch manifest (X8):** before a mission, the operator commits how many decisions the mission will produce. The function CheckMission later reports a shortfall if records are missing.

## Two commit modes

- **Per-record mode:** one record per transaction. The chaincode checks everything at commit time.
- **Batched mode:** the Merkle root of 32 records per transaction. This is faster, but registry checks move to audit time. Decisions that release or ground a flight should use per-record mode.

# Security properties in plain words

We state seven properties as security games. In a game, an attacker tries to break the property, and we bound the attacker's chance of success by the chance of breaking SHA-256 or a signature scheme.

| Property | Plain meaning |
|---|---|
| P1 Binding | a committed record cannot later point to different data |
| P2 Registry consistency | a committed decision uses a registered model and an approved configuration |
| P3 Replay soundness | RAP accepts only if the stored data matches the record |
| P4 Replay completeness | RAP accepts every honest record |
| P5 Omission evidence | dropped records of a dispatched mission leave a visible gap or shortfall |
| P6 Explanation uniqueness | one window has exactly one valid explanation |
| P7 Input origin | with signed inputs, the window came from the named drone |

We also wrote a **ProVerif** model. ProVerif is a tool that checks security protocols automatically against an attacker who controls the network. It proved all 8 queries for our design. It automatically found the counter-grinding attack on the old seed rule. It also found an attack when we removed Fabric's read check at commit time. So that check is necessary.

# Experiments

## Research questions

- **RQ1:** How much does an operator gain by explanation shopping under each record format, and which binding of EBAR stops which attack?
- **RQ2:** Is replay deterministic across environments and models, and what does it cost?
- **RQ3:** What throughput, latency, fault tolerance and storage does the ledger offer under Raft and SmartBFT?
- **RQ4:** How well does the federated detector work, and how do the aggregation rules behave under adaptive Byzantine attacks?

## Datasets

| Id | Dataset | Content | Role |
|---|---|---|---|
| D1 | UAV Attack Dataset | real PX4 flights with attacks | external test only |
| D2 | PX4-SIH fleet (ours) | 200 simulated flights with attacks | primary dataset |
| D3 | GPS spoofing | receiver signal features | detection |
| D4 | ALFA | real flights with faults | detection |
| D5 | synthetic generator | synthetic telemetry | control |
| D8 | UAV-SEAD | real flights with anomalies | detection, FL |
| D9 | RflyMAD | real flights with faults | detection |
| D10 | UAV-NIDD | network captures with intrusions | detection |

D6 and D7 were planned but dropped before the experiments.

## Where the experiments ran

- **Laptop:** an Intel Core i5 with 8 GiB of memory for Linux. The whole Fabric network ran in Docker containers on this one machine. We call this a single-host Docker emulation of a three-organisation network. Each container was limited to one CPU.
- **Hyperledger Caliper 0.7.1** sent transactions at fixed rates and recorded the latency of each one.
- **Kaggle:** large machine-learning grids ran on Kaggle's free cloud notebooks.
- **Microsoft Azure:** two studies (X13, X19) ran the network on separate cloud machines in up to three regions.

## Rules we followed

- **Pre-registration:** before the main grids, we wrote down every hypothesis, metric and threshold in a file and tagged it in git. Nothing was tuned afterwards. Every later study is labelled **exploratory** and was written down before it ran.
- **Seeds:** every learning cell used 10 random seeds. Every ledger cell used 3 repetitions.
- **Statistics:** Wilcoxon signed-rank tests with Holm correction for many comparisons, and equivalence tests (TOST).
- **No invented results:** a script exports every number from the result files into the paper.

## All experiments at a glance

| Id | Question | Where |
|---|---|---|
| E1 | shopping gains under four record formats, three datasets, 1, 2 or 4 approved configurations | Kaggle |
| E2 | bit-exact replay of 1,000 records across laptop, container and Kaggle | laptop, Kaggle |
| E3 | detection on seven datasets, federated and central, two model types | Kaggle |
| E4 | eight aggregation rules against six attacks on D2 | Kaggle |
| E5 | four rules against four attacks on D8 and D5 | Kaggle |
| E6 | when are Krum-type rules valid as attackers increase | Kaggle |
| E7 | ledger throughput, latency and storage: Raft and SmartBFT, two policies, two commit modes, six rates | laptop |
| E8 | network faults: delay, loss, partitions | laptop |
| E9 | differential privacy against utility and attacks | Kaggle |
| X1 to X3 | convergence, attacker dose, Rep-Gated sensitivity | Kaggle |
| X4 | a SmartBFT fault diagnostic with orderer logs | laptop |
| X5 | the cost of one audited decision, end to end | laptop, Azure |
| X6 | the AK-RepW reputation rule of prior work | Kaggle |
| X7 | EBAR against plain score-and-hash anchoring | laptop |
| X8 | the dispatch manifest on the live network | laptop |
| X9, X9b | a stronger operator, counter grinding, the new seed rule | Kaggle |
| X10 | replay on a GPU | Kaggle |
| X11 | tuned detectors | Kaggle |
| X12 | 30 seeds instead of 10 | Kaggle |
| X13 | the ledger on three cloud machines, one and two regions | Azure |
| X14 | drone-signed inputs | laptop |
| X15 | shopping against strong detectors | Kaggle |
| X16 | removing one binding of EBAR at a time | re-analysis |
| X17 | replay with a tree model | laptop, Kaggle |
| X18 | ProVerif protocol model | laptop |
| X19 | larger cloud machines in three regions, with a machine failure | Azure |
| X20 | explainer sample size M and EBAR's seed spread | Kaggle |
| X21 | why each failed transaction failed | re-analysis |

## How to read a significance test

We compare two aggregation rules on the same seeds. For each seed we get two F1 scores. The Wilcoxon signed-rank test
asks whether one rule is better than the other more often and by more than chance would explain. Because we run many
tests, some would look significant by chance. The Holm correction raises the bar for each test to keep the overall
false-alarm rate at 5%. An equivalence test (TOST) asks the opposite question: are two rules close enough to count as
equal within a margin fixed in advance?

# Results

## RQ1: Explanation shopping

On D2, the honest explanation lost its top feature for {{EoneDTwoVOneHonest}}% of windows. With the baseline formats, the operator reached:

| Strategy | Success on D2 (baseline formats) |
|---|---|
| S1 background | {{EoneDTwoVOneSOne}}% |
| S2 seed and M | {{EoneDTwoVOneSTwo}}% |
| S3 model | {{EoneDTwoVOneSThree}}% |
| S4 method | {{EoneDTwoVOneSFour}}% |

With EBAR and one approved configuration, the explainer swap fell to {{EoneDTwoEbarCfgOneSFour}}%, the honest level. A model swap never committed, because the chaincode accepts only the active registered model. With two or four approved configurations at the same time, some choice returned ({{EoneDTwoEbarCfgTwoSFour}}% and {{EoneDTwoEbarCfgFourSFour}}%). So a regulator should keep exactly one configuration valid per model.

![fig_e1_shopping.png](E1: success rate of each shopping strategy under each record format.)

**A stronger operator (X9).** With 1,000 tries per window instead of about 200, the seed search on the baseline formats reached {{XnineSTwoThousandAsr}}%.

**Strong detectors (X15).** Is shopping only easy because the D2 detector is weak? We repeated the study on D10, where the federated model reached F1 {{XfifteenDTenFOne}}, and on D9 (F1 {{XfifteenDNineFOne}}). The baseline formats stayed exposed. On D10 the seed search succeeded for {{XfifteenDTenVOneSTwo}}% of windows against an honest rate of {{XfifteenDTenVOneHonest}}%. EBAR with one configuration gave {{XfifteenDTenEbarCfgOne}}% on D10 and {{XfifteenDNineEbarCfgOne}}% on D9. We had set a strict rule in advance: EBAR should lie within two points of the honest rate. This rule was not met. The gaps come from the one-seed rule, not from an attack.

**Every binding is needed (X16).** Removing any one binding of EBAR reopened an attack. Without a pinned seed and M, the success rate on D2 was {{EoneDTwoVOneSTwo}}%. With the counter-based seed it was {{XnineGOneThousandAsr}}%.

**A larger explainer sample (X20).** Does a larger M (more random permutations per explanation) shrink the swing between seeds? We tried M = 32, 128 and 512 on D2, D9 and D10 with 10 seeds each. On D2 the spread (standard deviation across seeds) fell from {{XtwentyDTwoMThirtyTwoSd}} to {{XtwentyDTwoMFiveTwelveSd}} points, and on D9 from {{XtwentyDNineMThirtyTwoSd}} to {{XtwentyDNineMFiveTwelveSd}}. On D10 it only fell from {{XtwentyDTenMThirtyTwoSd}} to {{XtwentyDTenMFiveTwelveSd}}. We had said in advance that the spread must at least halve on every dataset. D10 missed this. So a larger M is not a general fix. With M = 128 or more, EBAR was within two points of the honest rate on all three datasets. A larger M costs time: on D2 one explanation took {{XtwentyDTwoMThirtyTwoMs}} ms at M = 32 and {{XtwentyDTwoMFiveTwelveMs}} ms at M = 512.

## RQ2: Replay

All {{EtwoReplays}} replays were bit-exact: on the laptop, in a pinned Docker container and on Kaggle, with records built on either side. On a GPU, replay was bit-exact in 64-bit arithmetic ({{XtenCudaSixtyFourAccept}} of 1,000) but not in 32-bit ({{XtenCudaThirtyTwoAccept}} of 1,000). With a gradient-boosted tree model (F1 {{XseventeenFOne}}), all 1,000 records replayed bit-exactly on the laptop, in the container and on Kaggle.

## RQ3: The ledger

**Throughput and latency on the laptop (E7).** At 50 decisions per second, the median and p99 latency were {{EsevenRaftOutOfTwoFiftyTpsPFiveZero}} and {{EsevenRaftOutOfTwoFiftyTpsPNineNine}} ms on Raft-4, and {{EsevenBftOutOfTwoFiftyTpsPFiveZero}} and {{EsevenBftOutOfTwoFiftyTpsPNineNine}} ms on SmartBFT-4. The highest rate whose p99 latency stayed under the 20 s decision interval was {{FleetRaftRecordSafeTps}} decisions per second on both orderers.

![fig_e7_latency.png](E7: commit latency against offered load, one record per transaction.)

**Cost of one audited decision (X5).** Explaining, scoring and committing one decision took {{XfiveBftTotalPFifty}} ms with SmartBFT and {{XfiveRaftTotalPFifty}} ms with Raft at the median. Raft waits for its 2 s batch timeout when only one decision is in flight.

![fig_x5_cost.png](X5: where the time of one audited decision goes.)

**Cost over plain anchoring (X7).** At 10 and 25 decisions per second EBAR added only tens of milliseconds to the median latency and about {{LedgerRaftEbarOverPlainMinKib}} to {{LedgerRaftEbarOverPlainMaxKib}} KiB per decision to each peer's ledger.

**Storage.** One record per transaction added {{EsevenRaftRecordKib}} KiB to every peer's ledger per decision on Raft-4. Batching cut this to {{EsevenRaftBatchBytes}} bytes.

![fig_e7_storage.png](E7: ledger growth per decision.)

**Separate machines in three regions (X19).** On Azure machines in East Asia, South Central India and Japan East, Raft-4 committed every transaction up to 200 decisions per second. SmartBFT-4 committed every transaction up to 100 per second, then saturated at 200. After the overload, SmartBFT stopped committing for about eleven minutes. When we powered off the Org3 machine for about a minute, a few transactions failed during the outage, none after, and the restarted peer caught up to the same block height and hash.

**Why transactions failed (X21).** We classified every failed transaction in {{XtwentyoneRounds}} rounds. {{XtwentyoneRecordBadCounterPct}}% of per-record failures were not lost by the ledger. EBAR's own counter check rejected them. Each drone sends a decision every 20 s. When commit latency rose above 20 s, the next decision was endorsed before the previous one committed, and the counter check saw a gap. The practical rule: a drone's next decision should wait until the previous one commits.

**Missing records and signed inputs.** The dispatch manifest detected 3 dropped records of a 10-decision mission. Signed inputs changed the median latency by at most {{XfourteenMaxAbsDeltaPFiftyLow}} ms at 10 and 25 decisions per second.

## RQ4: The federated detector

The federated model was near-perfect on D5 and D10, reasonable on D9 and D4, and weak on D2, D3 and D8. A centralised gradient-boosted model was also weak on D2, D3 and D8. Tuned detectors reached at most F1 {{XelevenDTwoHgbFOne}} on D2. So these datasets are hard for every model we tried. The audit layer does not depend on the detector.

Under simple scaling attacks, robust rules beat FedAvg. Under adaptive attacks at high attacker fractions, several robust rules were significantly worse than FedAvg. No rule won everywhere.

![fig_e3_detection.png](E3: detection quality of the federated and central models on each dataset.)

![fig_e4_robustness.png](E4: F1 of each aggregation rule under each attack on D2.)

**Privacy (supplementary).** Differential privacy at ε = 8 lowered FedAvg's F1 on D2 from {{EnineFedAvgCleanNoDp}} to {{EnineFedAvgCleanEpsEight}}.

# What the work does not show

- EBAR proves that a registered model produced the decision from a committed window under the approved explainer. It does not prove that the window is true. A spoofed sensor gives a faithful, signed record of a false reading.
- EBAR pins the explanation procedure. It does not prove that a registered model is honest or fair.
- The regulator chooses the background. A biased regulator is outside the threat model.
- Most ledger numbers come from one laptop. The cloud runs used three machines with one CPU per container.
- The federated detector is weak on the main dataset, and transfer to the real attacked flights of D1 failed.
- Our four orderers belong to one orderer organisation. A real Byzantine-tolerant deployment needs orderers run by independent organisations.
- EBAR shows the model and data to the auditing organisations. Zero-knowledge proofs could hide them, at a much higher cost.

# How to reproduce the work

```
cd ~/xai-trust && source .venv/bin/activate
make test           # all unit tests
make verify-data    # checks every data file against its SHA-256 manifest
make smoke          # a 3-seed mini version of every experiment
make fabric-up-raft # start the Fabric network with Raft
make figures && make numbers && make paper
```

Large grids run on Kaggle from a code bundle built with make kaggle-bundle. Every Kaggle job checks that it runs the expected git commit.

# Frequently asked questions

**Why not put the whole explanation on the ledger?** Storing it does not stop the operator from choosing it. The
choice happens before the commit. EBAR removes the choice.

**Why not use a public blockchain?** The organisations are known, the data are sensitive, and decisions must commit in
seconds. A permissioned ledger fits these needs and costs no transaction fees.

**Does EBAR make the drone safer?** Not directly. It makes disputes resolvable. Anyone can check that a decision and its
explanation were computed as approved.

**Why is the detector weak on D2?** D2 has subtle simulated attacks and many flights. Every model we tried, including
tuned central models, was weak on it. The audit layer works with any registered model.

**Why did SmartBFT stop after an overload?** X19 kept no orderer logs. So we repeated the test on the laptop with full
logs (X22). Without added delay, SmartBFT recovered after every overload. With a delay of 38 ms on every orderer, the
stall came back. After the second overload the four orderers ended in different views: {{XtwentytwoWViewOne}},
{{XtwentytwoWViewTwo}}, {{XtwentytwoWViewThree}} and {{XtwentytwoWViewFour}}. A BFT ordering service needs three of
four orderers in the same view to agree on a block. No three were, so no block was ordered for the last
{{XtwentytwoWStallMin}} minutes of the run. No node crashed.

We then ran the delayed test twice more (X23). The repeat failed in a related way. One orderer fell behind in the
first overload and never caught up. The other three still agreed and kept ordering the old backlog. But every new
submission waited too long, timed out, and all four probe rounds failed. In the second run we capped the input at
{{XtwentythreeCap}} decisions per second. Then every probe round committed every transaction. Each run happened only
once, so this is not proof that a cap always works. Still, a deployment should limit the input rate below
saturation.

**Is the counter rule a weakness?** It turns very high latency into rejections. That is safe, because no record is
silently reordered. A client should wait for a commit before sending the drone's next decision.

**What would a zero-knowledge version add?** It could hide the model from auditors. It would cost far more computation
per decision.

# Glossary

| Term | Meaning |
|---|---|
| Attack-risk score p | the model's probability that a window shows an attack |
| Background set | reference rows that stand in for missing features in SHAP |
| Byzantine | a participant that may behave arbitrarily or maliciously |
| CAS | content-addressed store: the file name is the hash of the file |
| Chaincode | Fabric's name for a smart contract |
| Endorsement | peers run a transaction and sign the result |
| Explanation shopping | choosing among valid explanations before the commit |
| F1 score | harmonic mean of precision and recall |
| FedAvg | federated averaging of client updates |
| Hash | a short fingerprint of data |
| p50, p99 | the median and the 99th percentile of latency |
| Pre-registration | writing down hypotheses and analyses before seeing results |
| Raft | crash-fault-tolerant ordering protocol |
| SHAP | Shapley-value explanations |
| SmartBFT | Byzantine-fault-tolerant ordering protocol of Fabric |
| Window | a few seconds of drone telemetry turned into one feature vector |

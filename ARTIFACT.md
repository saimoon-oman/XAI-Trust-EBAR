# Artifact: Evidence-Bound, Replay-Verifiable Audit Records for Federated UAV Attack-Risk Scoring on Hyperledger Fabric

This repository reproduces every figure, table and number of the article. Numbers in the manuscript are LaTeX macros
generated from `results/v2/tables/*.csv`; nothing is typed by hand.

## 1. Quick path (minutes): regenerate figures, tables and numbers from the archived results

| Step | Command | Time (laptop, 1 core) |
|---|---|---|
| Environment | `docker build -f Dockerfile.ml -t xai-trust-ml:v2 .` (or `python3.12 -m venv .venv && pip install -r requirements-lock.txt`) | ~10 min |
| Python unit tests (355) | `make test` | ~2 min |
| Chaincode unit tests (54) | `cd src/chain/fabric_v2/chaincode-ebar && npm ci && npm test` | ~1 min |
| Caliper packages (ledger runs and one cross-language test) | `cd src/chain/fabric_v2/caliper && npm ci` | ~3 min |
| Data integrity | `make verify-data-public` (files in this repository) or `make verify-data` (all datasets, after rebuilding D1 and D9) | ~1 min |
| All summary tables and figures | `make figures` (hashes in `results/v2/figures/HASHES.json`; bit-identical on re-run) | ~2 min |
| All number macros | `make numbers` writes `paper/journal/generated/numbers.tex`. Compare with `results/v2/numbers.tex` | < 1 min |
| Smoke run of every federated grid (1 seed) | `make smoke SMOKE_OUT=/tmp/smoke` | ~20 min |
| Clean-room check | `bash tools/cleanroom.sh` (no-cache image build plus the steps above) | ~40 min |

Python 3.12, packages pinned in `requirements-lock.txt`. Every random choice uses `numpy.random.Generator(PCG64(...))`
seeded from the run configuration. BLAS is single-threaded.

## 2. Full path: re-run the experiments

Experiment ids match the manuscript. E1-E9 are confirmatory (pre-registered). X1-X23 are exploratory additions, each
written into `docs/preregistration.md` before it ran.

| Id | What it measures | Code / config | Where it ran |
|---|---|---|---|
| E1 | Explanation shopping and fidelity (RQ1) | `src/experiments/v2/e1_shopping.py`, `e1_fidelity.py`, `configs/e1.yaml` | Kaggle CPU (16 shards) |
| E2 | Bit-exact replay across environments (RQ2) | `src/experiments/v2/e2_rap_local.py`, `tools/merge_e2x.py` | laptop, Docker, Kaggle |
| E3 | Detection on eight datasets | `python -m experiments.v2.run_grid src/experiments/v2/configs/e3_detection.yaml` | Kaggle (10 shards) |
| E4 | Robust aggregation under poisoning | `configs/e4_main.yaml`, `configs/e4_supp.yaml` | Kaggle |
| E5, E6 | Secondary metrics, validity map | `configs/e5_secondary.yaml`, `configs/e6_validity.yaml` | Kaggle |
| E7 | Ledger rate sweep, Raft-4 and SmartBFT-4 | `src/chain/fabric_v2/caliper/run_e7_block.sh` | laptop, Docker |
| E8 | Ledger faults and recovery | `src/chain/fabric_v2/chaos/run_e8_block.sh <raft4\|bft>` | laptop, Docker |
| E9 | Privacy (raw-data locality, DP) | `configs/e9_privacy.yaml` | Kaggle |
| X1-X3, X6 | Convergence, dose-response, gate sensitivity, AK-RepW | `configs/x1_convergence.yaml`, `x2_dose.yaml`, `x3_repgate_sens.yaml`, `x6_akrepw.yaml` | Kaggle |
| X4 | SmartBFT memory diagnostic | `SAVE_ORD_LOGS=1 SCEN="N3 N4" bash src/chain/fabric_v2/chaos/run_e8_block.sh bft 3` | laptop |
| X5 | Cost per decision, end to end | `src/chain/fabric_v2/chaos/run_x5.sh`, `src/experiments/v2/x5_pipeline.py` | laptop, Azure |
| X7, X8 | EBAR against plain score+hash records; dispatch manifest | `src/chain/fabric_v2/chaos/run_x7.sh`, `src/experiments/v2/x8_dispatch.py` | laptop |
| X9, X9b | Stronger operator; the seed-rule fix | `src/experiments/v2/x9_budget.py`, `x9b_seed_rule.py` | Kaggle CPU |
| X10, X11 | GPU replay; tuned detectors | `src/experiments/v2/x10_gpu_replay.py`, `x11_detector.py` | Kaggle GPU |
| X12 | E4 with 30 seeds | `configs/x12_e4_seeds.yaml`, `tools/x12_analysis.py` | Kaggle |
| X13 | Ledger on Azure, two regions | `src/chain/fabric_v2/azure/provision.sh`, `create_layout_b.sh`, `x13_block.sh`, `measure_vm1.sh` | Azure |
| X14 | UAV-signed inputs | `src/chain/fabric_v2/chaos/run_x14.sh`, `src/experiments/v2/x14_signed.py`, `tools/x14_*.py` | laptop |
| X15 | Shopping with strong detectors | `src/experiments/v2/x15_strong.py` | Kaggle CPU |
| X16 | Ablation of EBAR's bindings | `tools/x16_ablation.py` | laptop |
| X17 | Replay with a tree detector | `src/experiments/v2/x17_tree_replay.py` | laptop, Docker, Kaggle |
| X18 | ProVerif protocol model | `verification/*.pv`, `tools/x18_proverif.py` | laptop |
| X19 | Ledger on Azure, three regions, machine failure | `src/chain/fabric_v2/azure/x19/` | Azure |
| X20 | Explainer sample size M | `src/experiments/v2/x20_m_sweep.py` | Kaggle CPU |
| X21 | Cause of every failed transaction | `tools/fail_taxonomy.py` | re-analysis |
| X22 | SmartBFT stall after overload | `src/chain/fabric_v2/chaos/run_x22.sh <L\|W>` | laptop |
| X23 | Repeat of the X22 stall and a 50 tx/s admission cap | `src/chain/fabric_v2/chaos/run_x23.sh <W2\|C>`, then `python tools/x22_analysis.py x23` | laptop |

Grid runs are resumable (`--skip-done`) and shardable (`--shard k/n`). Kaggle notebooks are generated by
`tools/make_kaggle_kernels.py` from a code bundle (`tools/make_kaggle_bundle.py`) and merged with
`tools/merge_kaggle.py`, which checks that every pre-registered run is present exactly once.

**Hardware used.** Laptop: Intel Core i5, 12 GB RAM (Linux subsystem limited to 8 GB), Docker Engine; Fabric 3.1.5,
Caliper 0.7.1; each peer and orderer pinned to 1 CPU. Kaggle: CPU notebooks (4 cores) and GPU notebooks for X10/X11.
Azure: 4-vCPU Linux machines in two (X13) or three (X19) regions.

## 3. Data

| Id | Dataset | In the archive | Licence / access |
|---|---|---|---|
| D2 | PX4-SIH fleet (generated for this work) | generator (`src/sim/px4/`), flight list, splits and data card (`data/processed/px4sih/`). The processed windows (`windows.csv.gz`, 47 MB) are not included; regenerate with `make px4-plan`, `make px4`, then `python -m data.px4sih --build` | CC BY 4.0 |
| D5 | synthetic telemetry | generator only (`src/telemetry_gen.py`, deterministic) | CC BY 4.0 |
| D1 | UAV Attack Dataset (IEEE DataPort, doi:10.21227/00dg-0d12) | **not redistributed**: download from IEEE DataPort (free login), place as in `data/DATASHEET.md`, then `python -m data.uav_attack --build` | CC BY 4.0 (publisher terms) |
| D3 | GPS spoofing (Mendeley, doi:10.17632/z7dj3yyzt8.3) | adapter `python -m data.mendeley --build` (raw file named in `data/DATASHEET.md`) | CC BY 4.0 |
| D4 | ALFA (doi:10.1184/R1/12707963.v1) | adapter `python -m data.alfa --build` | CC BY 4.0 |
| D8 | UAV-SEAD (Hugging Face) | adapter `python -m data.uav_sead --build` | CC BY 4.0 |
| D9 | RflyMAD (Kaggle mirror `xianglile/rflymad`) | **not redistributed** (non-commercial licence); download, then `python -m data.rflymad --build` | non-commercial |
| D10 | UAV-NIDD (Zenodo 15125851) | adapter `python -m data.uav_nidd --build` | CC BY 4.0 |

Sources, files, checksums and licences of every raw download are listed in `data/DATASHEET.md`; `make data` rebuilds all processed datasets from them; `make verify-data` checks them against the frozen manifest.

## 4. Pre-registration and provenance

`docs/preregistration.md` fixes hypotheses, grids, metrics and margins for E1-E9. It was frozen before the main grids
ran. Exploratory additions X1-X23 are written in the same file, each before it ran, with readings fixed in advance.
Every deviation is listed in its *Deviations* section. Every Kaggle run stores the code-bundle manifest (git commit,
clean tree), the environment and the package versions next to its results under `results/v2/raw/`.

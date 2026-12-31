# Evidence-bound, replay-verifiable audit records for federated UAV attack-risk scoring on Hyperledger Fabric

Code, data and results for the journal extension of *Explainable Federated Learning for On-Chain UAV Trust Scoring
in Blockchain-Based Medical Delivery* (IEEE CSDE 2026, paper `ieee-csde_5433`).

**Author:** Saimoon Al Farshi Oman, Department of CSE, Bangladesh University of Business and Technology, Dhaka.
**Status:** a journal manuscript based on this work is in preparation. The manuscript is not in this repository.
**Project website:** linked in this repository's *About* panel (GitHub Pages, served from the `gh-pages` branch).

## The problem in one paragraph

Drone operators use a model to score each drone's attack risk. A blockchain can store each score and its
explanation, so nobody can change them later. But a ledger only fixes what was written. It does not stop an operator
from trying many explanation settings first and then writing the one that looks best. We call this
*explanation shopping*. On the older record formats an operator could hide the true top feature in up to
96.0% of decisions after 1,000 tries.

## What this repository contains

- **EBAR**, an audit record for Hyperledger Fabric. It binds each decision to a registered model, a hashed input
  window and one regulator-approved explainer configuration with a fixed seed.
- **RAP**, a replay protocol. Any organisation can recompute a recorded decision and its explanation from the record.
  5,000 of 5,000 replays were bit-exact across a laptop, a pinned container and Kaggle.
- **Chaincode** (Node.js) with model registry, counters, dispatch manifests and UAV-signed inputs.
- **A federated-learning workload** with eight aggregation rules on eight UAV datasets.
- **A ProVerif model** of the protocol (`verification/`). All 8 queries hold for the design.
- **All raw results** under `results/v2/`: Kaggle runs, Fabric/Caliper logs from a laptop and from Azure, tables and
  figures. Every number in the manuscript is generated from these files.

## Quick start (about 15 minutes)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
make test                 # unit tests (Python); chaincode tests: cd src/chain/fabric_v2/chaincode-ebar && npm test
make verify-data-public   # sha256 check of the data files in this repository
make figures              # all v2 tables and figures from results/v2 (bit-identical, see results/v2/figures/HASHES.json)
make numbers              # every number of the manuscript -> paper/journal/generated/numbers.tex
diff paper/journal/generated/numbers.tex results/v2/numbers.tex   # should print nothing
```

A Docker route is in `Dockerfile.ml`. Full instructions, the experiment-to-script map and the hardware we used are in
[`ARTIFACT.md`](ARTIFACT.md).

## Re-running experiments

- Federated grids run on Kaggle CPU notebooks. `tools/make_kaggle_bundle.py` and `tools/make_kaggle_kernels.py`
  build them. Put your own Kaggle username where the kernel metadata says `YOUR_KAGGLE_USERNAME`.
- Ledger experiments need Docker and the Fabric 3.1.5 test network (`src/chain/fabric_v2/network/`). They are
  sized for a laptop with 8 GB for Linux.
- The Azure scripts (`src/chain/fabric_v2/azure/`) need your own subscription. Copy `ssh_config.example` to
  `ssh_config` and fill in your hosts.

## Pre-registration

The confirmatory experiments were fixed in [`docs/preregistration.md`](docs/preregistration.md) before they ran.
Studies added later are labelled exploratory, were written down before they ran, and are reported even when they
missed their pre-set reading. All deviations are listed in that file.

## Data

Two datasets are not in this repository because their terms do not allow it: D1 (UAV Attack Dataset, IEEE DataPort)
and D9 (RflyMAD, non-commercial licence). `data/DATASHEET.md` says where to get them and how to rebuild the
processed files. All other processed datasets are included with their licences. For the other datasets, the processed window files (`windows.csv.gz`) are not included because of their size; `data/DATASHEET.md` and `ARTIFACT.md` say how to rebuild them.

## Licences

- Code: MIT ([`LICENSE`](LICENSE)).
- Our results, figures, documentation and the D2 PX4-SIH dataset: CC BY 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
- Third-party datasets keep their own licences (see each `data/processed/*/datacard.md`).



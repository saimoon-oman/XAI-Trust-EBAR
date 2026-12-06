# XAI-Trust journal extension (v2): one-command targets (B_Technical_Requirements.md §6).
# Every Python target runs single-threaded BLAS with PYTHONPATH=src (CLAUDE.md §1.6, B §6).
# Placeholder targets print "TODO (phase Pxx)" and exit non-zero so they can never be
# mistaken for a successful run.

SHELL  := /bin/bash
VENV   ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)

export OMP_NUM_THREADS      := 1
export MKL_NUM_THREADS      := 1
export OPENBLAS_NUM_THREADS := 1
export PYTHONPATH           := src

define todo
	@echo "TODO (phase $(1)): '$@' is not implemented yet."; exit 2
endef

.PHONY: help test fingerprint verify-data verify-data-public freeze-data px4-plan px4 data smoke \
        e1 e2 e3 e4 e5 e6 e7 e8 e9 \
        kaggle-bundle fabric-up-raft fabric-up-raft4 fabric-up-bft fabric-down \
        figures numbers paper docker-ml docker-test

help:
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

## --- Built in P00 ---------------------------------------------------------
test: ## all unit tests (v1 + v2)
	$(PYTHON) -m pytest -q tests

fingerprint: ## print environment fingerprint JSON
	$(PYTHON) tools/env_fingerprint.py

docker-ml: ## build the reproducible ML image xai-trust-ml:v2
	docker build -f Dockerfile.ml -t xai-trust-ml:v2 .

docker-test: ## run the test suite inside xai-trust-ml:v2
	docker run --rm xai-trust-ml:v2 python -m pytest -q tests

## --- Placeholders (filled in by later phases) -----------------------------
verify-data: ## sha256 check against data/MANIFEST.sha256
	$(PYTHON) tools/data_manifest.py --verify

verify-data-public: ## sha256 check of the data files present (public checkout without D1/D9)
	$(PYTHON) tools/data_manifest.py --verify --present-only

freeze-data: ## write data/MANIFEST.sha256 (data freeze, CP2 only)
	$(PYTHON) tools/data_manifest.py --write

px4-plan: ## write the deterministic D2 flight plan
	$(PYTHON) -m sim.px4.fleet --plan

px4: ## fly pending D2 flights (PX4 SIH container, one at a time; resumable)
	$(PYTHON) -m sim.px4.fleet --run

data: ## rebuild all processed datasets (sequential)
	for m in uav_attack mendeley alfa uav_sead rflymad uav_nidd px4sih; do $(PYTHON) -m data.$$m --build || exit 1; done

GRIDS = e3_detection e4_main e4_supp e5_secondary e6_validity e9_privacy

SMOKE_OUT ?= results/v2/raw/smoke
smoke: ## 1-seed reduced grid of every v2 FL config, timed (SMOKE_OUT; default results/v2/raw/smoke/)
	mkdir -p $(SMOKE_OUT)
	for g in $(GRIDS); do $(PYTHON) -m experiments.v2.run_grid $$g.yaml --smoke --out $(SMOKE_OUT)/$$g.jsonl || exit 1; done

counts: ## run counts of every v2 grid vs A §5.5
	for g in $(GRIDS); do $(PYTHON) -m experiments.v2.run_grid $$g.yaml --count || exit 1; done

e1: ## E1 explanation-shopping (RAP)
	$(call todo,P06)
e2: ## E2 cross-environment shopping
	$(call todo,P06)
e3: ## E3 robust FL v2
	@echo "e3: e3_detection is a Kaggle grid (P08): python -m experiments.v2.run_grid e3_detection.yaml --count; see kaggle/kernels/"; exit 2
e4: ## E4 main pre-registered grid (Kaggle)
	@echo "e4: e4_main is a Kaggle grid (P08): python -m experiments.v2.run_grid e4_main.yaml --count; see kaggle/kernels/"; exit 2
e5: ## E5 robustness on secondary datasets (Kaggle)
	@echo "e5: e5_secondary is a Kaggle grid (P08): python -m experiments.v2.run_grid e5_secondary.yaml --count; see kaggle/kernels/"; exit 2
e6: ## E6 grid (Kaggle)
	@echo "e6: e6_validity is a Kaggle grid (P08): python -m experiments.v2.run_grid e6_validity.yaml --count; see kaggle/kernels/"; exit 2
e7: ## E7 ledger performance (Caliper)
	$(call todo,P09)
e8: ## E8 ledger chaos / fault injection
	$(call todo,P09)
e9: ## E9 privacy
	@echo "e9: e9_privacy is a Kaggle grid (P08): python -m experiments.v2.run_grid e9_privacy.yaml --count; see kaggle/kernels/"; exit 2

kaggle-bundle: ## build kaggle/bundle/*.zip from the current commit
	$(PYTHON) tools/make_kaggle_bundle.py

fabric-up-raft: ## single-host Docker emulation, Raft ordering
	bash src/chain/fabric_v2/network/up_raft.sh
fabric-up-raft4: ## single-host Docker emulation, Raft with 4 orderers (same nodes as BFT)
	bash src/chain/fabric_v2/network/up_raft4.sh
fabric-up-bft: ## single-host Docker emulation, BFT ordering
	bash src/chain/fabric_v2/network/up_bft.sh
fabric-down: ## tear down the Fabric emulation
	bash src/chain/fabric_v2/network/down.sh

figures: ## regenerate all v2 summary tables + figures from results/v2/tables (hashes -> results/v2/figures/HASHES.json)
	PYTHONPATH=src MPLBACKEND=Agg $(PYTHON) -m experiments.v2.analyze_all
numbers: ## write paper/journal/generated/numbers.tex and check the results/discussion sections for bare numbers
	PYTHONPATH=src $(PYTHON) tools/export_numbers.py
	$(PYTHON) tools/check_numbers.py
paper: ## build paper/journal/main.pdf (figures + numbers from results/v2; LaTeX in the texlive Docker image)
	bash tools/build_paper.sh

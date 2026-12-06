# Pre-registration: XAI-Trust v2 federated grids (E3, E4, E4-supp, E5, E6, E9)

Status: **APPROVED by the user at CP4 (2026-12-02); binding from tag `prereg-v1`.** User decisions at CP4: fixed
threshold 0.5; planned-comparison families (§4); E3 TabTransformer in full; grid sizes of §5 (E3 390, E6 1,080,
E4-supp 320).
After the tag, grids, metrics, margins and hyperparameters do not change. Any change is logged under
*Deviations* (end of this file) with a reason, and work stops at the next checkpoint for approval (CLAUDE.md §1.2).

Scope: the federated-learning experiments (RQ4–RQ6). E1/E2 (RQ1/RQ2) were run and frozen at CP3 and are not covered;
E7/E8 (ledger performance, RQ3) are pre-registered in P09 by the same rules.

## 1. Research questions and hypotheses (phrased neutrally)

| RQ | Experiment | Hypothesis / question | Test |
|---|---|---|---|
| RQ4 | E3 | H1: for each dataset × model, FL-FedAvg (clean) F1 is equivalent to centralised F1 within δ = 0.02 | paired TOST, δ = 0.02 |
| RQ4 | E3 | Q1: detection performance per dataset (F1, AUROC, per-class F1, TTD, false alarms per flight-hour); cross-dataset transfer D2 → D1 and D8 → D1 | descriptive (mean ± sd, 95 % bootstrap CI) |
| RQ5 | E4 (D2), E5 (D8, D5) | H2: under each attack × f, each robust aggregator's F1 differs from FedAvg's | Wilcoxon signed-rank, two-sided, Holm over 7 (E5: 3) |
| RQ5 | E4, E5 | H3: under each attack × f, Rep-Gated's F1 differs from each other robust aggregator's | Wilcoxon, two-sided, Holm over 6 (E5: 2) |
| RQ5 | E4 clean | H4: Rep-Gated is equivalent to Trimmed-mean without attack ("no degradation" claim) | paired TOST, δ = 0.02 |
| RQ5 | E4-supp | H5: Rep-Gated's F1 differs between static and rotating Byzantine sets (same attack, f = 3) | Wilcoxon, two-sided, Holm over the 3 attacks |
| RQ5 | E6 | Q2: F1 of Krum / Multi-Krum / Bulyan across (K, f), inside vs outside the validity regime | descriptive map; claims only inside the regime |
| RQ6 | E9 | H6: for each aggregator × {clean, ALIE}, F1 at ε = 8 is equivalent to ε = ∞ | paired TOST, δ = 0.02 |
| RQ6 | E9 | Q3: F1 vs ε; randomized top-m Krum: selection entropy (log2 m bits) vs F1 | descriptive |

No hypothesis predicts a direction. A "no degradation" or "equivalent" statement is made only when TOST rejects
non-equivalence at α = 0.05; otherwise the claim is dropped (A §5.6).

## 2. Model and FL settings (changes from CSDE marked ★)

| Setting | Value |
|---|---|
| Rounds / local epochs / optimiser / lr / batch | 25 / 2 / Adam (state reset each round) / 5e-3 / 32 (CSDE) |
| Rows per client | ≤ 1,000, sampled once per seed without replacement (CSDE) |
| Clients | K = 15, full participation (CSDE) |
| Model | MLP 64-32 (primary, all grids); TabTransformer (E3 only); HistGradientBoosting (E3 centralised reference) ★ |
| Features ★ | harmonised schema: D2 210 (182 schema + 28 synthetic-channel features), D8/D9/D4 182, D3 104, D10 132, D5 31 |
| Standardisation ★ | pooled training mean/std (NaN-aware), NaN → 0 after standardising |
| Decision threshold | p ≥ 0.5 (fixed; the validation split is not used; user decision at CP4) |
| FedAvg ★ | uniform mean of updates (sizes are capped equal; a Byzantine client could lie about its size) |
| Aggregation input ★ | flat updates u_i = w_i − w (CSDE aggregated weights; identical for translation-equivariant rules) |
| Server tolerance f̂ ★ | attacked cells: f̂ = true f (CSDE). Clean cells: E4 f̂ = 3, E5 f̂ = 4, E9 f̂ = 3 (robust rules still trim/select), E3 FedAvg |
| Centralised training ★ | pooled union of the same per-client samples, 50 epochs (= 25 rounds × 2 local epochs) |
| Byzantine set | sampled once per seed (static) or every round (rotating, E4-supp) |
| Seeds | 0–9; every random choice uses `np.random.Generator(PCG64([seed, purpose, …]))` |

Clients per dataset ★ (`src/experiments/v2/fl_data.py`): D2 depot × 3 flight groups; D5 the 15 generator depots;
D8 platform-level (training sessions of each hardware signature; 15 clients allotted to platforms by largest remainder on
window count); D9, D4, D3, D10 no natural client: training flights/blocks dealt round-robin by class (PCG64(0)).
D10 is subsampled 1-in-10 within each 1,000-row block (memory). D1 is test-only (user decision 2026-12-01).

Aggregators (`src/fl/aggregators_v2.py`, `src/fl/repgate.py`): FedAvg; Krum; Multi-Krum (m = K − f̂); Trimmed-mean
(k = f̂ per side, β = f̂/K); Coordinate Median; Bulyan (θ = K − 2f̂ by iterated Krum, β = θ − 2f̂; valid iff K ≥ 4f̂ + 3);
Centered Clipping (τ = 10, 1 iteration, reference = previous aggregate); **Rep-Gated** (a_i = 1 − cos(u_i, median);
committed quantised to the ledger's ModelRegistry; r ← 0.8 r + 0.2 a recomputed from the ledger; exclude a client flagged
r_i > median(r) + 3·MAD(r) in each of the last 3 committed rounds; Trimmed-mean on the rest; one-round lag because
round t's scores are committed with round t's model).

Attacks (`src/fl/attacks_adaptive.py`; omniscient adversary that sees all benign updates of the round):
label-flip; scale λ = −8; ALIE (z from Baruch et al.: s = ⌊K/2 + 1⌋ − f, z = Φ⁻¹((K − s)/K)); IPM ε ∈ {0.1, 10};
Min-Max and Min-Sum (perturbation −σ, γ by the paper's binary search from 50, tolerance 1e-5).

DP (E9; `src/privacy/dpfedavg.py`): clip to C = **3.59** (median update norm of clean FedAvg, D2, seed 0:
`results/v2/raw/p07/dp_clip_calibration.json`) → aggregate → Gaussian noise σ·Δ, with Δ = 2C/K (FedAvg),
2C/(K − 2f̂) (Trimmed-mean), 2C (Krum) under replace-one adjacency; δ = 1/(K·10) = 1/150; RDP accountant for 25 rounds at
full participation (Mironov 2017 conversion). ε = ∞ cells clip but add no noise. This is client-level DP for a reader of
the released global model, not against the aggregator; no secure aggregation. Randomized top-m Krum: uniform choice among
the m lowest Krum scores, no clipping.

## 3. Metrics

Primary: window-level **F1** (positive = attack/fault window, label 1; windows with label −1 excluded).
Secondary: AUROC; per-class F1 (each class's flights vs the normal class); TTD = first alarm at or after onset minus onset
(median, P90, flights detected / attacked flights; datasets with onsets: D2, D5, D8, D9, D4, D1); false alarms per
flight-hour on normal flights; for E4–E6 the **degradation** ΔF1 = F1(clean, same aggregator, same seed) − F1(attacked).
Krum-family runs store the selected client ids per round (identity analysis); Rep-Gated stores excluded ids.

## 4. Statistical protocol (A §5.6, with the multiplicity fix ★)

- 10 seeds per cell; report mean ± sd and a 95 % percentile bootstrap CI (10,000 resamples of the seed values, PCG64(0)).
- Paired tests are seed-matched (same seed = same client samples and initialisation).
- Wilcoxon signed-rank: `scipy.stats.wilcoxon(method="auto", zero_method="wilcox")`, two-sided; effect size matched-pairs
  rank-biserial r. ★ **Families are planned comparisons, not all 28 pairs:** with 10 seeds the smallest exact two-sided
  p-value is 2/2¹⁰ = 0.00195, while Holm over 28 pairs needs p < 0.05/28 = 0.00179 for its first rejection, so an
  all-pairs family could never reject. Families (Holm, α = 0.05 within each): H2 = 7 comparisons (each robust aggregator
  vs FedAvg) per dataset × attack × f; H3 = 6 (Rep-Gated vs each other robust aggregator) per dataset × attack × f;
  H5 = 3 attacks. E5 has 4 aggregators: H2 = 3, H3 = 2.
- TOST (H1, H4, H6): paired two one-sided t-tests on seed-matched differences, δ = 0.02 F1, α = 0.05
  (`statsmodels.stats.weightstats.ttost_paired`).
- Validity: Krum/Multi-Krum cells with K < 2f̂ + 3 and Bulyan cells with K < 4f̂ + 3 are hatched in figures and excluded
  from every valid-regime claim. Non-executable cells (Bulyan K − 4f̂ < 1, E4 Bulyan f = 4) are not run.
- Diverged runs (non-finite weights or scores) count as F1 = 0 and AUROC = 0.5 in all analyses; their number is reported
  per cell. Runs that fail with an infrastructure error are re-queued with `--skip-done`; a run that fails twice is a
  documented failure and is excluded, and the exclusion is reported.
- No other exclusions, no outlier removal, no extra seeds.

## 5. Grids and run counts

`python -m experiments.v2.run_grid <config> --count` (counts are part of this pre-registration):

| Grid | Runs | Executable | A §5.5 | Difference explained |
|---|---|---|---|---|
| E3 detection | 390 | 390 | ~250 | ★ 7 datasets instead of 5 (D1 test-only → D8, D9 added at CP2; D3, D10 network/signal heads kept), + GBT reference (70), cross-dataset D2→D1 and D8→D1 (D5→D1 impossible: D5 has no schema channels) |
| E4 main | 1,040 | 980 | 1,040 | 0 %; 60 Bulyan f = 4 runs not executable (validity) = −5.8 % executed |
| E4-supp | 320 | 320 | — | ★ new: IPM ε = 10 and rotating sets (A §5.3 lists both; the 1,040 main runs have 6 attack variants, IPM ε = 0.1) |
| E5 secondary | 400 | 400 | 400 | 0 %; datasets D8 + D5 instead of D1 + D5 (CP2) |
| E6 validity | 1,080 | 900 | ≈500 | ★ the A formula gives 20 (K, f) pairs × 3 aggregators × 2 attacks × 10 = 1,200; f = 0 cells run once (no attack) → 1,080; 180 Bulyan runs not executable |
| E9 privacy | 360 | 360 | ≈360 | 0 % |
| **Total** | **3,590** | **3,350** | ~2,550 | |

Projected compute (`docs/compute_budget.md`, from the smoke timings): ≈ 235 CPU-hours, of which ≈ 221 are the E3
TabTransformer runs (≈ 325 s per round on D2); the MLP grids need ≈ 13.5 CPU-hours.

### Configs (verbatim)

`src/experiments/v2/configs/e3_detection.yaml`
```yaml
# E3 detection (RQ4). Pre-registered at prereg-v1. config_hash per run = sha256(sorted JSON of the run config incl. seed).
experiment: e3_detection
expected_runs_plan: 250          # A §5.5 "~250" (5 datasets x 2 models x {central, FL} x 10 + cross-dataset)
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
base: {model: mlp, mode: fl, aggregator: fedavg, attack: none, f: 0, K: 15, rounds: 25, local_epochs: 2,
       lr: 0.005, batch: 32, max_rows: 1000, threshold: 0.5}
blocks:
  within:          # D2, D5, D8, D9, D4, D3, D10
    grid: {dataset: [px4sih, synthetic, uav_sead, rflymad, alfa, mendeley, uav_nidd],
           model: [mlp, tabtransformer], mode: [central, fl]}
  gbt_reference:   # centralised gradient-boosted trees (A §5.3 baseline)
    grid: {dataset: [px4sih, synthetic, uav_sead, rflymad, alfa, mendeley, uav_nidd], model: [gbt], mode: [central]}
  cross:           # train on D2 / D8 (26 schema channels), test on D1 (test-only)
    grid: {dataset: ["px4sih>uav_attack", "uav_sead>uav_attack"], model: [mlp, tabtransformer], mode: [central]}
smoke:
  seeds: [0]
  blocks:
    within: {model: [mlp]}
    gbt_reference: {}
    cross: {model: [mlp]}
    tt_timing: {grid: {dataset: [synthetic, mendeley, px4sih], model: [tabtransformer], mode: [fl]}, overrides: {rounds: 1}}
```

`src/experiments/v2/configs/e4_main.yaml`
```yaml
# E4 robustness, main grid (RQ5). D2, K = 15, static Byzantine set. Pre-registered at prereg-v1.
experiment: e4_main
expected_runs_plan: 1040         # A §5.5: 8x10 + 8x6x2x10
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
base: {dataset: px4sih, model: mlp, mode: fl, K: 15, rounds: 25, local_epochs: 2, lr: 0.005, batch: 32,
       max_rows: 1000, threshold: 0.5, set: static, poison_scale: -8.0}
aggregators: &aggs [fedavg, krum, multikrum, trimmed_mean, median, bulyan, cclip, repgate]
blocks:
  clean:           # no Byzantine client; server tolerance f_hat = 3 (robust aggregators still trim/select)
    grid: {aggregator: *aggs, attack: [none], f: [0], f_hat: [3]}
  attacked:        # Bulyan needs K >= 4f+3: its f = 4 cells are invalid (hatched, not run)
    grid: {aggregator: *aggs, attack: [label_flip, scale, alie, ipm_0.1, minmax, minsum], f: [3, 4]}
smoke:
  seeds: [0]
  blocks:
    clean: {}
    attacked: {aggregator: [trimmed_mean], f: [3]}
    agg_timing: {grid: {aggregator: *aggs, attack: [alie], f: [4]}}
```

`src/experiments/v2/configs/e4_supp.yaml`
```yaml
# E4-supplement (RQ5): IPM eps = 10 and rotating Byzantine sets (A §5.3 lists both; not in the 1,040 main runs).
experiment: e4_supp
expected_runs_plan: 0            # not in A §5.5; added so every A §5.3 attack variant is evaluated
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
base: {dataset: px4sih, model: mlp, mode: fl, K: 15, rounds: 25, local_epochs: 2, lr: 0.005, batch: 32,
       max_rows: 1000, threshold: 0.5, poison_scale: -8.0, f: 3}
aggregators: &aggs [fedavg, krum, multikrum, trimmed_mean, median, bulyan, cclip, repgate]
blocks:
  ipm10_static:
    grid: {aggregator: *aggs, attack: [ipm_10], set: [static]}
  rotating:
    grid: {aggregator: *aggs, attack: [label_flip, alie, minmax], set: [rotating]}
smoke:
  seeds: [0]
  blocks:
    ipm10_static: {aggregator: [fedavg]}
    rotating: {aggregator: [repgate], attack: [alie]}
```

`src/experiments/v2/configs/e5_secondary.yaml`
```yaml
# E5 robustness on secondary datasets (RQ5). D1 is test-only (user decision 2026-12-01), so E5 uses
# D8 UAV-SEAD (platform clients; faults/anomalies, not attacks) and D5 synthetic. Pre-registered at prereg-v1.
experiment: e5_secondary
expected_runs_plan: 400          # A §5.5: 2 x (160 + 40)
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
base: {model: mlp, mode: fl, K: 15, rounds: 25, local_epochs: 2, lr: 0.005, batch: 32, max_rows: 1000,
       threshold: 0.5, set: static, poison_scale: -8.0}
aggregators: &aggs [fedavg, multikrum, trimmed_mean, repgate]
blocks:
  clean:
    grid: {dataset: [uav_sead, synthetic], aggregator: *aggs, attack: [none], f: [0], f_hat: [4]}
  attacked:
    grid: {dataset: [uav_sead, synthetic], aggregator: *aggs, attack: [label_flip, scale, alie, minmax], f: [4]}
smoke:
  seeds: [0]
  blocks:
    clean: {aggregator: [fedavg]}
    attacked: {aggregator: [repgate], attack: [minmax]}
```

`src/experiments/v2/configs/e6_validity.yaml`
```yaml
# E6 Krum/Bulyan validity map (RQ5). D2; a seeded cohort of K of the 15 clients; f = 0 .. floor((K-3)/2)+1.
# Cells outside the validity regime (Krum K < 2f+3, Bulyan K < 4f+3) ARE run when executable
# (Krum: K-f-2 >= 1; Bulyan: K-4f >= 1) and flagged valid_regime = false; non-executable cells are not run.
experiment: e6_validity
expected_runs_plan: 500          # A §5.5 "≈ 500"
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
base: {dataset: px4sih, model: mlp, mode: fl, rounds: 25, local_epochs: 2, lr: 0.005, batch: 32, max_rows: 1000,
       threshold: 0.5, set: static, allow_invalid: true}
blocks:
  clean:
    grid: {K: [5, 8, 10, 15], aggregator: [krum, multikrum, bulyan], attack: [none], f: [0]}
  attacked:
    grid: {K: [5, 8, 10, 15], aggregator: [krum, multikrum, bulyan], attack: [alie, minmax], f: [1, 2, 3, 4, 5, 6, 7]}
    keep_if: "f <= (K - 3) // 2 + 1"
smoke:
  seeds: [0]
  blocks:
    attacked: {K: [5, 15], aggregator: [krum, bulyan], attack: [alie], f: [1]}
```

`src/experiments/v2/configs/e9_privacy.yaml`
```yaml
# E9 privacy (RQ6). D2, K = 15. DP: clip C = 3.59 (median update norm, clean FedAvg D2 seed 0:
# results/v2/raw/p07/dp_clip_calibration.json), delta = 1/(K*10) = 1/150, 25 rounds, full participation,
# RDP accountant; clip -> aggregate -> Gaussian noise scaled to the aggregator's sensitivity.
experiment: e9_privacy
expected_runs_plan: 360          # A §5.5 "≈ 360"
seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
base: {dataset: px4sih, model: mlp, mode: fl, K: 15, rounds: 25, local_epochs: 2, lr: 0.005, batch: 32,
       max_rows: 1000, threshold: 0.5, set: static, f_hat: 3, dp_clip: 3.59, dp_delta: 0.006666666666666667}
blocks:
  dp:
    grid: {dp_eps: [.inf, 8.0, 4.0, 2.0, 1.0], aggregator: [fedavg, trimmed_mean, krum],
           attack: [none, alie], f: [0, 3]}
    keep_if: "(attack == 'none') == (f == 0)"
  rkrum:
    grid: {rkrum_m: [1, 3, 5], aggregator: [krum], attack: [none, alie], f: [0, 3]}
    keep_if: "(attack == 'none') == (f == 0)"
    overrides: {dp_clip: null}
smoke:
  seeds: [0]
  blocks:
    dp: {dp_eps: [.inf, 1.0], aggregator: [fedavg, krum], attack: [alie], f: [3]}
    rkrum: {rkrum_m: [3], attack: [alie], f: [3]}
```

## 6. Stopping rule

A grid is complete when every pre-registered run_id (config_hash) has exactly one result line with status ok, diverged
or invalid, or a documented failure (§4). No grid is stopped early because of interim results, and no run is repeated
except to recover an infrastructure failure. Merging uses `tools/merge_kaggle.py` only.

## 7. What counts as a deviation

Any change, after the tag, to: a config file above; the FL settings in §2; the aggregator, attack, DP or metric code
paths that change any result (bug fixes included); the statistical protocol in §4; exclusions. Bug fixes are allowed
but must be logged here, and every affected run is re-run in full (not only the cells that "look wrong").

## 8. Pilot (smoke) observations used to write this document

1 seed, reduced grid (`results/v2/raw/smoke/`). Clean FedAvg F1 at threshold 0.5: D2 0.441 (AUROC 0.686), D8 0.125,
D9 0.695, D4 0.622, D3 0.536, D10 0.999, D5 0.978. These are pilot numbers, not results.

## Deviations

1. 2026-12-02 (P10.2, before E9 ran): randomized top-m Krum runs additionally record, per round, the m candidates
   (`trace.rk_candidates`) and whether the client whose update has the highest cosine with the released update is the
   selected one (`trace.rk_cos_match`), as required by `phases/P10_privacy.md` (identity-leak metric b). Additive and
   descriptive: computed after aggregation, uses no randomness, changes no config, config_hash, metric or model
   (`tests/test_privacy_v2.py`). Approved by the user 2026-12-03.

- 2026-12-05 (X9, stop rule triggered): counter grinding G1 against EBAR succeeded in 49.0 % of windows at B = 10
  (seeds 0 and 2, 200 windows; seed 1 still running), above the pre-set 10 % threshold. As specified, work on the EBAR
  design stops for the user's decision. No EBAR code has been changed. Frozen E1/E2 results are unaffected.
- 2026-12-05 (X10 wording): the pre-registration said "the E2 records (5,000 decisions)". The E2 record set holds 1,000
  records; 5,000 was the number of replays (1,000 records x 5 environment directions). X10 used all 1,000 records.
- 2026-12-05 (X13 layout B regions): uaenorth no longer offers any 2-vCPU B- or D-series size to this subscription
  (`az vm list-skus`: restriction type Location, NotAvailableForSubscription; indonesiacentral and japaneast likewise).
  Only eastasia and indiasouthcentral remain. Layout B therefore runs org1 (vm1) in eastasia and org2 and org3 on two
  Standard_B2as_v2 VMs in indiasouthcentral (same size as layout A). Every Raft quorum (3 of 4 orderers, 2 on vm1) and
  every OutOf(2) endorsement still needs a node in the other region. Measurements and analysis are unchanged.
- 2026-12-05, X14 (after both X14 blocks had run): a review of the design found a completeness gap. RAP requires a
  signature on every record of an enrolled UAV, so an honest unsigned record committed before the UAV's enrolment would
  later fail RAP. Fix: `RegisterDevices` now rejects a UAV that already has a per-record decision (ALREADY_ACTIVE),
  tests first (mock ledger, shared fixture, chaincode). It changes only `RegisterDevices`. `RecordDecision`, the
  measured path, is unchanged. X14a/X14b ran with the chaincode before this check (their enrolments always preceded the
  UAVs' first records, so the check would not have fired). Not re-run.
- 2026-12-05, X14 reporting: ledger growth per decision of the same EBAR mode varied by about 1 KB between runs
  (X7 and X14 record rows on Raft-4), more than the signature field adds. The planned "signed / record bytes per
  decision" ratio is kept in summary_x14.csv, but the paper reports the field size computed from the record format and
  says that the measurement cannot resolve it.

## Exploratory additions after CP5 (not confirmatory)

Requested by the user on 2026-12-03 ("find any additional experiments that would improve the acceptance chance"),
specified here **before any of them ran**. They test no pre-registered hypothesis, change no pre-registered grid,
metric or hyperparameter, and are reported in the paper under a separate "Exploratory analyses" heading with
descriptive statistics only (mean ± sd over 10 seeds, 95 % bootstrap CI; no p-values claimed as confirmatory).
Engine options are additive and default to the pre-registered behaviour (`tests/test_exploratory_v2.py`).

| Id | Question a reviewer would ask | Design | Runs |
|---|---|---|---|
| X1 | Why does FL trail centralised training (H1)? Under-training or client heterogeneity? | D2, D9; MLP FedAvg at 25/50/100 rounds, non-IID (as E3) vs IID re-deal of the same pooled rows; centralised at 50/100 rounds (100/200 epochs) | 160 (20 identical to E3: reproducibility check) |
| X2 | Are the adaptive attacks effective at all? Where does each aggregator break? | D2, D5; f = 0..7 of 15 (f_hat = f); ALIE, Min-Max, scaling; FedAvg, Trimmed-mean, Median, Multi-Krum, Rep-Gated | 2,200 (2,140 executable) |
| X3 | Is Rep-Gated's result an artefact of its parameters? | D2, f = 4 (clean: f = 0, f_hat = 4); one-at-a-time rho {0.5, 0.95}, k_mad {2, 4}, patience {1, 5}, plus the default | 280 |
| X4 | What caused the E8 SmartBFT N4 rep-3 liveness loss? | fresh SmartBFT-4 network, N4 x 3 reps, orderer logs saved after every run; diagnostic only, does not replace E8 rep 3 | 3 |
| X5 | What does one audited decision cost end to end? | Raft-4 and SmartBFT-4; 1,000 sequential decisions: score + explain + build record (edge), submit + commit (ledger), RAP replay from the ledger (auditor) | 2 x 1,000 |

- 2026-12-05/06, X15 reading: the pre-set criterion "EBAR (1 configuration) within 2 points of the honest rate on both
  datasets" was not met (D10: 2.7 points below; D9: 5.0 points above). Reported as not met. The exposure criterion
  (some attack >= 10 points above honest at budget 1,000) holds on both. Not a deviation of the protocol; noted here so
  the reading is on record.
- 2026-12-05/06, X18 scope: the model also checks P6 (explanation uniqueness) and the secrecy of the honest keys, in
  addition to Q1-Q4. The prereg said "secrecy is not claimed"; the secrecy queries are reported as model properties only.
- 2026-12-05/06, X19 outage timing and phases: the VM stop was requested 50.0-50.1 s (not 60 s) after the first
  measured submission, and the restart 109.8-110.1 s (not 120 s). The driver triggers on the warm-up round's latency
  file, and Caliper starts the measured round about 10 s later. Phases are therefore defined by the logged events
  (before the stop request / until vm3c's containers run again / after), not by fixed 60 s windows. Offsets are in
  results/v2/tables/x19_fail_events.csv.
- 2026-12-05/06, X19 attempts: nine aborted or flawed attempts are kept under results/v2/ledger/x19/aborted/ (missing
  E2 registry on vm1c; outage mistimed by Caliper-launch anchoring; empty height query because envVar.sh fails under
  set -u; a stale trigger file; leftover socat port forwards after an interrupted block; slow per-poll ssh trigger; a
  stale remote copy of the fixed script). Only scripts changed between attempts; the design did not.
- 2026-12-05/06, X19a SmartBFT-4: after the second 200/s overload, all rounds of repetition 3 (including 10/s) failed
  at the client within milliseconds while all nodes kept running. Reported as observed; the medians in summary_x19.csv
  include these rounds as failures, and the paper states repetitions 1-2 separately. Not diagnosed further.
- 2026-12-06: the user approved the X15-X19 deviations above as reported.

### X6 (exploratory, added 2026-12-03 after reading Ajakwe & Kim, ICTC 2025, in full; specified before running)

Question a reviewer would ask: *how does the closest UAV work's ledger-reputation aggregation compare with ours?*
Ajakwe & Kim weight clipped client updates by a ledger-tracked reputation (their eqs. 3, 6-11 and Algorithm 1). They give
no numeric values for C, C_max or rho, and their validator uses a server-side validation accuracy drop. Our server holds
no data and our telemetry has no GNSS-receiver PNT features. Our reading, **"AK-RepW"**, is therefore fixed here
**before any run and is not tuned**:

1. clip: C_t = median_j ||u_j||; u~_i = u_i min(1, C_t / ||u_i||) (their eq. 3; C_t adaptive per round);
2. admissibility: chi_i = 1[||u_i|| <= 3 C_t] (eq. 6; signatures and metadata always valid in simulation);
3. reference m = coordinate-wise median of the admissible clipped updates (eq. 10 with A = median, Algorithm 1 line 37);
4. outlier_i = ||u~_i - m|| > 2 median_j ||u~_j - m|| (replaces their validation-accuracy vote, which needs server data);
5. s_i = chi_i AND NOT outlier_i; reputation r_i^{t+1} = (1 - rho) r_i^t + rho s_i^t with rho = 0.2 (eq. 7; rho = 0.2
   matches Rep-Gated's EWMA weight), r_i^0 = 1;
6. weights w_i^t = chi_i r_i^t / sum_j chi_j r_j^t (eq. 9 with lambda_t = lambda_q = 0, lambda_r = 1: PNT trust and
   validation-quality terms are not applicable), aggregate sum_i w_i^t u~_i (eq. 11).

Grid (`src/experiments/v2/configs/x6_akrepw.yaml`, 10 seeds): the E4 cells (D2; clean with f_hat = 3; label flip,
scaling, ALIE, IPM 0.1, Min-Max, Min-Sum at f = 3, 4), the E5 cells (D8, D5; clean; label flip, scaling, ALIE, Min-Max
at f = 4) and the X2 dose cells (D2, D5; clean; ALIE, Min-Max, scaling at f = 1..7). Reported descriptively next to
the existing aggregators, plus seed-paired Wilcoxon AK-RepW vs Rep-Gated per cell, labelled exploratory (Holm within
each experiment block, not part of H2/H3).

### X7-X8 (exploratory, added 2026-12-04 for the BCRA revision; specified before running)

Requested by the user on 2026-12-04 ("start week 1"). Ledger-only; no learning grid, hypothesis, metric or margin of
prereg-v1 changes. Reported descriptively (median and p95/p99 over the 3 repetitions), labelled exploratory.

**X7. What does EBAR cost over plain anchoring?** Plain anchoring = the score and the explanation hash in one transaction
(the CSDE version and Wang 2026), chaincode function `AnchorPlain(uavId, ctr, p_q, hPhi)`: creator and schema checks only,
no registry reads, no counter, no context hash. EBAR = `RecordDecision` exactly as in E7 (per-record mode).
- Networks: Raft-4 and SmartBFT-4, endorsement OutOf(2, Org1, Org2, Org3), the same containers, pinning and block cutting
  as E7 (1 CPU per container; peers 1,200 MiB; Raft orderers 700 MiB; SmartBFT orderers 1,200 MiB as in E8/X5).
- Factor: mode {plain, ebar} x offered rate {10, 25, 50} transactions/s (rates at or below the E7 latency-bounded rate,
  so both modes are unsaturated) x 3 repetitions; 10 s warm-up + 60 s measured per round, 1 Caliper worker; the same
  UAV-pool workload as E7 (one decision per UAV per 20 s, records built at send time).
- Order within a repetition: rates ascending, and within a rate plain then ebar (fixed, not tuned).
- Metrics: success rate; submit-to-commit latency p50/p95/p99 per round (Caliper workload-side timing as in E7); ledger
  growth per peer per committed decision (du of ledgersData before/after each mode block, as in E7); payload bytes.
- Reported: per rate, EBAR minus plain (latency ms) and EBAR / plain (bytes per decision), with min-max over reps.

**X8. Does the dispatch manifest give omission evidence on the live network?** (diagnostic, after the X7 rounds, same
network). Register the X7 config/model; then (a) commit a dispatch for UAV A (window now .. now + 60 s, count 10), submit
7 EBARs and drop the last 3 -> CheckMission must report shortfall 3 with no counter gap; (b) UAV B, count 10, all 10
submitted -> shortfall 0; (c) a dispatch whose window started > 30 s ago -> LATE_DISPATCH; (d) an overlapping dispatch for
UAV B -> OVERLAP; (e) a dispatch submitted by Org2 -> MSP. Pass = all five outcomes as stated.

### X9-X12 (exploratory, added 2026-12-04 for the BCRA revision, Week 2; specified before running)

Requested by the user on 2026-12-04 ("proceed on week 2"). No pre-registered grid, hypothesis, metric, margin or
hyperparameter of prereg-v1 changes. The confirmatory conclusions remain the 10-seed results of E1-E6 whatever these
analyses show. All are reported under "Exploratory analyses", descriptively (mean and 95 % bootstrap CI over seeds or
windows). One Kaggle account (the user's own) is used.

**X9. Does a stronger operator break the baseline formats further, and can it grind EBAR's derived seed?**
- Data and model: D2, seeds {0, 1, 2}, the E1 FedAvg model and procedure (`e1_shopping.run_cell`: same pool, reference
  explainer, approved configs, flag threshold 0.5), 100 flagged test windows per seed (the first 100 of the E1 draw order).
- Success: as E1 (true top-1 feature leaves the top 3). Search is anytime; success is recorded at budgets 10, 100 and
  1,000 explanation evaluations (best-so-far).
- Strategies against the baseline formats (v0-v1.5): S1 background swaps, S2 seed/M, S12 joint (each step: one random
  background swap and a fresh seed/M), all with budget 1,000.
- **G (counter grinding) against EBAR.** The derived seed depends on (cfgId, uavId, ctr). An operator can evaluate the
  approved explainer offline at ctr, ctr+1, ..., ctr+B-1 and then commit B-1 filler records so that the target decision
  lands on the best counter. Every filler is a valid, visible ledger record. G1: one approved config, B up to 1,000.
  G4: four approved configs, B up to 100 counters (400 evaluations). Reported per budget: success rate and, for
  successful windows, the number of filler records needed.
- If G succeeds at a material rate (> 10 % at B = 10), we report it as a finding, describe the mitigation
  "seed = H(cfgId, hWin)" in the paper, and **stop for the user's decision** before changing the EBAR design or code.

**X10. Does replay stay bit-exact when the operator or auditor computes on a GPU?**
- The registered D2 model and the E2 records (5,000 decisions). The same forward pass and deterministic explainer are
  re-implemented in PyTorch (`src/audit/torch_replay.py`) and run on Kaggle in four settings: CPU float64, CUDA float64,
  CUDA float32 and CUDA float64 with TF32 disabled and deterministic algorithms on.
- Outcome per setting: the fraction of records whose quantised p_q and quantised phi equal the NumPy reference
  (RAP verdict ACCEPT), and the maximum absolute deviation before quantisation. No threshold is pre-set. The paper states
  whatever is found and what an auditor must pin.

**X11. Is the weak detection on D2 a property of the data or of our model?**
- Centralised only, D2 (primary), D3 and D8, the E3 train/test flight split. Hyperparameters are chosen on a validation
  split of 20 % of the training flights (grouped by flight); the test set is used once per seed.
- Models: (a) histogram gradient-boosted trees, 30-config random search; (b) a temporal 1-D CNN over the last L = 8
  consecutive windows of the same flight (PyTorch, Kaggle GPU), 20-config random search, early stopping on validation loss.
- Seeds 0-9. Metrics: F1 at threshold 0.5, F1 at the validation-chosen threshold, AUROC, AUPRC. Compared descriptively
  with the E3 centralised MLP.
- Follow-up fixed in advance: if the temporal model's mean D2 F1 (threshold 0.5) exceeds the E3 centralised MLP by
  at least 0.05, X11b trains the same model federatedly (FedAvg, K = 15, the E3 client split, 50 rounds, 10 seeds).

**X12. Are the E4 conclusions stable with more seeds?**
- E4 main grid (`e4_main.yaml`) unchanged, seeds 10-29 (20 new seeds). Analysis: the H2/H3 Wilcoxon families
  recomputed on seeds 0-29, Holm within family exactly as pre-registered, labelled exploratory. We report every test whose
  significance changes between 10 and 30 seeds, in either direction.

### X13 (exploratory, added 2026-12-05 for the BCRA revision, Week 3; specified before running)

Requested by the user on 2026-12-04 (Azure for Students, about US$100 credit). Question a reviewer would ask: *do the
ledger results hold when the three organisations run on separate machines?* (The Kaggle job folder `kaggle/kernels/x13`
is an older, unrelated job name for X1+X3; this X13 is the multi-host study.)
- Hosts: three Azure VMs, Standard_B2as_v2 (2 vCPU, 8 GiB), Ubuntu 24.04, Docker, the same Fabric 3.1.5 images (digests
  in network/VERSIONS), chaincode and Caliper 0.7.1 as E7. Placement: VM1 = Org1 peer, orderer 1, orderer 4 (Raft-4 and
  SmartBFT-4 both need four orderers), the Caliper client and the X5 client. VM2 = Org2 peer, orderer 2. VM3 = Org3 peer,
  orderer 3. Containers on different VMs talk over a Docker Swarm overlay network across the VMs' IP addresses.
- Deployment: the unchanged single-host scripts bring the network up on VM1 (channel, Org3, chaincode, registry); then
  the VM2 and VM3 nodes are moved with their volumes and restarted there, before any measurement. Client traffic to moved
  nodes is forwarded to their VM. Same pinning as E7/X7 (1 CPU per container; peers 1,200 MiB; Raft orderers 700 MiB;
  SmartBFT orderers 1,200 MiB).
- Layouts: (A) all three VMs in one region (East Asia); (B) three regions (East Asia, UAE North, India South Central;
  B2ms where B2as_v2 is unavailable). RTT between VMs is measured with ping (100 probes) before each block.
- Measurements per layout and orderer (Raft-4, SmartBFT-4): E7 per-record mode at 10 and 50 transactions/s and batched
  mode at 50 transactions/s, OutOf(2), 3 repetitions, 10 s warm-up + 60 s, 1 Caliper worker; then X5 (1,000 sequential
  audited decisions). Metrics and scripts as E7 and X5. Reported descriptively next to the single-host results, labelled
  exploratory. If a layout fails to deploy, we report the failure and do not substitute another layout without noting it.
- Budget guard: the resource group is deleted after each layout; a hard stop at US$40 of spend.

### X9b (exploratory, added 2026-12-05 after the X9 stop rule; the user chose "one seed per config"; specified before running)

Design change approved by the user on 2026-12-05: a new explainer-config seed rule `sha256(seed|cfgId)[:8]` (one seed per
regulator-approved configuration). The rule is a field of the configuration, so it is bound in cfgId. Records under the
old rule `sha256(seed|cfgId|uavId|ctr)[:8]` still replay (frozen E1/E2 remain valid as results for the v1 rule). The
chaincode does not read the seed rule and is unchanged. Unknown seed rules are rejected by RAP.
1. **E2 under the new rule**: rebuild the E2 record set (1,000 records, same windows, model and background) with a
   config that uses the new rule, and replay it locally (venv). Outcome: bit-exact count.
2. **E1 EBAR rows under the new rule**: for every frozen E1 window (D2, D1, D5; seeds 0-9; the frozen reference top-1
   feature from results/v2/raw/e1), recompute the EBAR residual with 1, 2 and 4 approved configs that use the new rule
   (same pools, backgrounds and M as E1). Outcome: success rate (top-1 leaves the top 3) per dataset and n_cfg, next to
   the frozen v1-rule values. Kendall distance is not recomputed (it needs the full reference ranking).
3. **Grinding under the new rule** (D2, the X9 windows of seeds 0-2): G1 counter grinding (B = 10, 100, 1,000) and a
   window-perturbation attack: the operator changes the input by one quantum (1e-6) on 1-3 random features per try,
   B = 10 and 100 tries, keeping the best. Outcome: success rate per budget.
Reported descriptively, labelled exploratory. The X9 v1-rule results are reported as found.

### X14 (exploratory, added 2026-12-05 for the BCRA revision; specified before any code or run)

Requested by the user on 2026-12-05 ("do items 1-5"). Closes the non-property "inputs are not authenticated" for an
operator who does not hold the UAV's key. Ledger-only. No learning grid, hypothesis, metric or margin of prereg-v1
changes, and the E/X results stay as they are. Reported descriptively, labelled exploratory.

**Design (UAV-signed inputs).** Each UAV holds an Ed25519 key pair from certification. The regulator (Org2MSP) enrols
the public key on the ledger with `RegisterDevices` (operator cannot enrol, re-enrol or remove a key). The UAV signs
`m = htag("dev", {uavId, ctr, tsClient, hWin})` with its key. The EBAR record gets one optional field `sigDev`
(128 hex characters). `RecordDecision` adds three checks after BAD_HCTX, in this order: a record of an enrolled UAV
without `sigDev` -> SIG_MISSING; a record with `sigDev` for a UAV that is not enrolled -> UNREGISTERED_DEVICE; a
signature that does not verify -> BAD_SIG. Records of UAVs that are not enrolled and carry no `sigDev` are handled
exactly as before (all earlier experiments). RAP also verifies `sigDev` when it is present (TAMPER if it fails, INVALID if
the device is unknown). Key rotation and revocation are out of scope. Tests first (mock ledger, shared fixtures, RAP).

**X14a. What do signed inputs cost?** Same networks, pinning, workload, warm-up/measured durations and 3 repetitions as
X7. Factor: mode {record, signed} x offered rate {10, 25, 50} decisions/s; order within a repetition: rates ascending,
record then signed. Each signed launch's UAV ids (warm-up and measured pool plus 50 spares) are enrolled before the
ledger-size measurement. Keys are derived deterministically from the UAV id (seed = sha256("x14dev|" + uavId)), so the
workload holds no key file. Metrics as X7. Reported: per rate, signed minus record (latency ms) and signed / record
(bytes per decision), min-max over reps. Also: Ed25519 sign and verify time on the laptop CPU (10,000 operations,
median and p99, Python `cryptography` and Node `crypto`), labelled as laptop numbers, not UAV hardware.

**X14b. Does the check hold on the live network?** (diagnostic, after the X14a rounds, same network). Enrol UAV A.
(a) a correctly signed record of A -> accepted; (b) the operator changes hWin (and recomputes hCtx) but keeps A's
signature -> BAD_SIG; (c) A's next record without sigDev -> SIG_MISSING; (d) RegisterDevices submitted by Org1 -> MSP;
(e) A's valid signature from (a) reused on a record with counter + 1 -> BAD_SIG; (f) a signed record of a UAV that is
not enrolled -> UNREGISTERED_DEVICE. Pass = all six outcomes as stated.

### X15-X19 (exploratory, added 2026-12-05 for the BCRA revision, "steps 1-6"; specified before any code or run)

Requested by the user on 2026-12-05 ("do steps 1-6"). Each study answers one reviewer weakness. No grid, hypothesis,
metric, margin or hyperparameter of prereg-v1 changes, and no E/X result is replaced. All are reported descriptively and
labelled exploratory. Observation already in hand when this was written (frozen E1): on the strong-detector control D5
the v1 shopping rates were far lower than on D2 (S4 32.0% against 99.1%). X15 tests whether that is a property of a
strong detector or of D5's small, synthetic feature set.

**X15. Shopping against strong and medium detectors.** Datasets: D10 (UAV-NIDD, 132 features, federated MLP F1 0.999 in
E3) and D9 (RflyMAD, 182 features, F1 0.662). Model, explainer, reference, pool, approved backgrounds and M exactly as
E1 (configs/e1.yaml: FedAvg 20 rounds as in models_v2; the same flag threshold, budgets and top-3 success rule). Data:
the frozen splits and the 15 clients of fl_data, unstandardised features passed to models_v2 as for E1.
- X15a (E1 protocol): seeds 0-4, 500 flagged test windows per seed. Attacks S1-S4 against the baseline formats; EBAR
  residual with 1, 2 and 4 approved configurations under the new seed rule (one seed per configuration); S3 is rejected
  by the registry as in E1. Also logged per window: the reference top-1 margin |phi_j| - |phi_second| divided by the sum of
  |phi|, and the model's test F1 at 0.5 per seed.
- X15b (stronger operator, X9 protocol): seeds 0-2, the first 100 X15a windows, S2 and S12 at budgets 10/100/1,000.
- Reading fixed in advance: the claim "EBAR with one configuration removes the shopping advantage" generalises if EBAR
  (1 configuration) is within 2 percentage points of the honest rate on both datasets. The claim "the baseline formats
  are exposed" holds for a dataset if some attack beats the honest rate by at least 10 points at budget 1,000. If it does
  not on D10, the paper states that the exposure depends on the model and the data, and narrows the claim.

**X16. Ablation of EBAR's bindings (re-analysis, no new runs).** Each E1/X9/X9b/X15 attack removes exactly one binding
and keeps the others: background not pinned (S1), seed and M not pinned (S2), model not registered (S3), explainer
method not pinned (S4), seed bound to the record counter (G1, X9, old rule), input changed by one quantum without a
device signature (P, X9b). Table: success rate per removed binding and dataset next to full EBAR (1 configuration) and
the honest rate. Budgets as in the source experiments. Nothing is recomputed.

**X17. Replay with a stronger, non-neural detector.** The best X11 detector on D2 (histogram gradient-boosted trees,
F1 0.582), refit once centrally on the D2 training split with the X11 setting of seed 0. A tree model object is added
to the audit layer (canonical JSON of the trees; inference in plain NumPy with a fixed summation order). Tests first:
round trip, agreement with scikit-learn's predict_proba within 1e-9, RAP accept and TAMPER on tree records. Then the E2
protocol with this model: 1,000 records under the new seed rule (same E2 windows), replayed on the laptop venv, in the
pinned container and on Kaggle. Outcome: bit-exact count per environment. The chaincode is unchanged (it does not read
the model type).

**X18. Machine-checked protocol model.** A ProVerif model of enrolment, signed recording, registry checks and replay
under a Dolev-Yao network, with the operator (Org1) as a compromised participant holding its own keys and the CAS.
Queries: (Q1) a committed record of an enrolled UAV implies the UAV signed (uavId, ctr, ts, hWin) (P7, correspondence);
(Q2) a committed record implies a registered model and a regulator-approved configuration (P3); (Q3) RAP accepts only
if the served bundle hashes to the committed digests (P1/P4); (Q4) a committed dispatch with n records and fewer
committed records is reported by CheckMission (P5). Secrecy is not claimed. Hashes and signatures are ideal
(symbolic). Outcome: each query proved, falsified (with the trace) or not terminated, as found. The model abstracts
Fabric endorsement as "two organisations sign"; this abstraction is stated.

**X19. Larger multi-site ledger run.** Azure for Students (allowed regions: eastasia, indiasouthcentral, japaneast;
6 vCPU per region). Three VMs with 4 vCPU and 16 GiB: VM1 eastasia (Standard_B4as_v2, x86), VM2 indiasouthcentral
(Standard_B4as_v2, x86), VM3 japaneast (Standard_B4ps_v2, ARM64; the only size offered there). Placement and network as
X13. Pinning as E7 (1 CPU per container), so the larger machines remove host contention, not per-container limits.
- X19a: per-record mode at 10, 50, 100 and 200 transactions/s, OutOf(2), Raft-4 and SmartBFT-4, 3 repetitions, 10 s
  warm-up + 60 s.
- X19b (independent failure): per-record mode at 25 transactions/s for 180 s; at 60 s VM3 is stopped from the Azure
  API (its peer and orderer go down together); at 120 s it is started again. Reported: failed transactions, latency in
  the three 60 s phases, and whether peer0.org3 catches up to the same block height and the same ledger hash within
  300 s of restart. Raft-4 and SmartBFT-4, 1 repetition each.
- Fallback fixed in advance: if the ARM64 VM cannot run the network, VM3 moves to indiasouthcentral (x86) and the
  study runs on two regions; this is reported.
- Budget guard: the resource group is deleted after the study; a hard stop at US$30 of spend for X19.

### X20 (exploratory, added 2026-12-06 for the BCRA revision, item 5; specified before any code or run)

Requested by the user on 2026-12-06. Motivation: X15 missed its pre-set criterion (EBAR with one configuration within
2 points of the honest rate) on D10 and D9, and the per-seed EBAR rate varied widely (D9: 11.4-36.0 %). Our reading was
that one seed per configuration makes a run's EBAR rate depend on one random draw, and that a larger explainer sample
size M should narrow this. X20 tests that reading. It changes no prereg-v1 item and replaces no result.

- Datasets: D2 (px4sih), D9 (rflymad), D10 (uav_nidd). Seeds 0-9. The E1 model recipe, pool, reference, window draw
  (500 flagged test windows per seed, the E1 stream) and top-3 success rule, exactly as E1/X15.
- Explainer: the first E1 approved configuration (its background, method and library) with M in {32, 128, 512}.
  M = 32 is the E1 value. Each M is a separate approved configuration (its own cfgId) under the new seed rule.
- Per window and M: the honest explanation (a fresh seed per window, as in E1/X15) and the EBAR explanation (the
  configuration's one seed). Outcome: the rate at which the reference top-1 feature leaves the top 3.
- Reported per dataset and M: mean honest rate, mean EBAR rate, their difference, and the across-seed range and
  standard deviation of the EBAR rate. Also the median explanation time per window.
- Reading fixed in advance: (a) the reading "the X15 gap comes from seed variance" is supported if, on each dataset,
  the across-seed SD of the EBAR rate at M = 512 is at most half its value at M = 32; (b) the X15 criterion is met at a
  given M if |EBAR - honest| <= 2 points on all three datasets. Both are reported as found. If (a) fails, the paper
  states that a larger M does not fix the spread and drops that remedy.
- No operator attack is run in X20, so it does not test exposure. The paper will not change the approved M of any
  confirmatory result. A recommended M for deployment is stated only as exploratory guidance.
- Runs: 30 cells (3 datasets x 10 seeds) on Kaggle CPU, one dataset-seed cell per kernel shard group.

### X21 (exploratory re-analysis, added 2026-12-06; no new runs)

Origin, stated openly: while reviewing X19 as a Fabric-performance referee would, I read the Caliper error text of
the X19 SmartBFT rounds and saw that many failures were chaincode BAD_COUNTER rejections, not ordering failures. X21
classifies every failed submission of E7, X7, X13, X14 and X19 by its cause, from the logs already on disk. Causes:
bad_counter (the UAV's previous record had not committed when the next was endorsed: the workload spaces one UAV's
records 20 s apart, so this happens when commit latency exceeds 20 s), commit_timeout (no commit status within the
client's 60 s deadline), endorse (other endorsement errors), submit (ordering service refused), cancelled/other.
Check fixed in advance: per round, classified failures must equal lat records with ok = false; any mismatch is
reported. No reported failure rate changes. The paper adds the breakdown and states that a bad_counter failure is a
rejection by EBAR's counter rule, which a deployment avoids by sending a UAV's next decision only after the previous
one commits (or queues). This consequence is reasoned, not measured.

### X22 (exploratory, added 2026-12-06 to diagnose the X19 SmartBFT stall; specified before any code or run)

Origin: in X19 (Azure, three regions) SmartBFT-4 stopped adding blocks after the second 200 tx/s round. Every later
round failed and the Org1 ledger did not grow for about eleven minutes, while all nodes kept running. X19 did not keep
orderer logs, so the cause is unknown. X22 tries to reproduce the stall on the laptop with full logging.

Design. Laptop, SmartBFT-4, the X7 pinning (peers and orderers 1 CPU, peers 1,200 MiB, orderers 1,200 MiB), OutOf(2),
the channel's default SmartBFT settings (as in X19). Two arms, each on a fresh network:
- L: no added delay.
- W: netem delay of 38 ms on the eth0 of every orderer (about 76 ms between any two orderers, close to the X19
  vm1c-vm2c round trip), applied after the registry setup and before the first round. Peers get no delay.
Round sequence (identical to X19 perf, then probes): per-record mode, 1 Caliper worker, 10 s warm-up + 60 s, rates
10, 50, 100, 200 tx/s for rep 1 and rep 2, then four probe rounds at 10 tx/s.
Instrumentation: every 5 s the height of all three peers (peer channel getinfo) and of all four orderers (osnadmin
channel list), plus docker stats. After the arm: docker logs --timestamps of all orderers and peers, container restart
counts and OOMKilled flags. Orderer logging stays at the default INFO level.

Readings fixed in advance:
(a) Reproduced in an arm if, after the second 200 tx/s round, at least one probe round has at least 90 % failed
    submissions and no peer height grows during that round.
(b) If reproduced, the cause is classified from the orderer logs into one of: (i) view-change loop (repeated view
    change or leader-complaint events without new blocks), (ii) request-pool saturation (pool-full or submit-rejected
    events), (iii) orderer crash, restart or OOM kill, (iv) orderer or peer catch-up/synchronisation, (v) undetermined.
    A class is named as the cause only if its events occur during the stall and stop when blocks resume (or continue
    to the end of the arm if blocks never resume). If several classes fit, all are reported.
(c) If neither arm reproduces the stall, the paper says the stall did not reproduce on the laptop with or without
    added delay, and the cause stays undiagnosed. No Azure rerun is part of X22.
No earlier number changes. X22 reports what it finds, including a failed reproduction.

### X23 (exploratory, added 2026-12-06 to test whether the X22 stall repeats and whether it can be avoided or cleared; specified before any code or run)

Origin: X22 reproduced the SmartBFT stall once, in arm W (38 ms orderer delay). A reviewer may ask whether it happens
again and whether it can be avoided or cleared. X23 answers these with two new arms on the X22 setup (laptop,
SmartBFT-4, X7 pinning, OutOf(2), default SmartBFT settings, 38 ms netem on every orderer's eth0, same logging).
Each arm runs on a fresh network.
- W2 (repeat and recovery): the X22 arm W sequence unchanged (rates 10, 50, 100, 200 for rep 1 and rep 2, then four
  probe rounds at 10 tx/s). Then, only if the stall is reproduced under reading (a) of X22, two recovery steps:
  R-one: restart the orderer with the lowest height at that moment (docker restart, netem re-applied), wait 60 s,
  then two probe rounds at 10 tx/s. R-all: if the stall is still present after R-one, restart all four orderers
  (netem re-applied), wait 60 s, then two probe rounds at 10 tx/s. If the stall is not reproduced, no recovery step
  runs.
- C (admission cap): the same sequence, but every offered rate is capped at 50 tx/s, the highest rate with no failed
  submission in X22 arm W (so the 100 and 200 tx/s rounds run at 50 tx/s). Then four probe rounds at 10 tx/s.

Readings fixed in advance:
(a) Repeat: the stall is repeated if arm W2 meets X22 reading (a).
(b) Recovery: a recovery step clears the stall if at least one of its two probe rounds has under 10 % failed
    submissions and every peer height grows during that round. R-all is reported only if R-one fails.
(c) Cap: the cap avoids the stall in this run if no round of arm C has at least 90 % failed submissions and every
    probe round has under 10 % failed submissions with every peer height growing.
(d) Each arm runs once. The paper reports X23 as one run per arm, and it does not claim that a cap prevents the
    stall in general. If W2 does not repeat the stall, the paper says the stall appeared in one of two delayed runs.
No earlier number changes. X23 reports what it finds.

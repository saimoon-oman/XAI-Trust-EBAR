# Claims checklist (P10; completed in P11/P12)

Every claim in the manuscript must match one row here. Wording in **bold** is mandatory; the right column lists
wording that must not appear. "First" claims use only the qualifiers locked in `docs/novelty_matrix.md`.

## Privacy (P10 acceptance)

| Topic | Required wording | Do not write |
|---|---|---|
| Default FL privacy (all grids except E9 DP cells) | **"raw-data locality"**: raw telemetry never leaves the client; model updates do | "privacy-preserving", "private FL", "differentially private" |
| E9 DP cells | **"client-level (ε,δ)-DP for the released global model"** (replace-one adjacency, δ = 1/150, 25 rounds, full participation, RDP accountant with Mironov's conversion, clip C = 3.59 → aggregate → Gaussian noise) | DP "against the aggregator" or "against the server"; record-level DP; "formal privacy" without ε, δ |
| Aggregator trust | **"no secure aggregation"**: the aggregator sees every client update in the clear | any implication that updates are hidden from the aggregator |
| Randomized top-m Krum | selection is uniform among the m lowest-score clients; a reader without the updates faces a 1/m posterior; **a reader holding all updates identifies the selected client** (cosine-match, measured in E9) | "anonymous", "unlinkable", "hides the contributor" |
| Equivalence statements (H6) | "equivalent within δ = 0.02 (paired TOST, α = 0.05)" only when TOST rejects | "no utility loss", "no degradation" without a TOST result |

## Scope (CLAUDE.md §1.8)

| Topic | Required wording |
|---|---|
| Fabric deployment | "single-host Docker emulation of a three-organisation network" |
| Model output | "attack-risk score p", trust s = 1 − p |
| Ledger performance (E7/E8) | numbers are for this emulation with each container pinned to 1 CPU (peers 1.2 GiB, orderers 700 MiB); rounds flagged `degraded` in `results/v2/tables/e7_ledger.csv` are reported as such, not as capacity |

# Real Hyperledger Fabric + Caliper (guideline Section 6.1)

Primary blockchain path — confirmed working end-to-end on this machine (Docker
+ Node.js both available per Section 0.1). `../mock_ledger.py` remains the
fast fallback (Section 6.2) and cross-check.

## Layout
- `fabric-samples/` — official Fabric samples + binaries + Docker images
  (gitignored; large, machine-specific, reproducible via the commands below)
- `chaincode-javascript/` — the XAI-Trust trust-score + explanation-hash
  contract (`UpdateTrustScore`, `GetTrustHistory`)
- `caliper-benchmarks/` — Caliper workspace: workload module, benchmark
  config, network config

## Reproducing the network + chaincode deployment
```bash
# 1. Fetch Fabric binaries + Docker images (already done; re-run is idempotent)
cd src/chain/fabric_caliper
curl -sSLO https://raw.githubusercontent.com/hyperledger/fabric/main/scripts/install-fabric.sh
chmod +x install-fabric.sh
./install-fabric.sh docker binary

# 2. Bring up the test network and create the channel
#    NOTE: deliberately NOT using -ca — see log.md's Architectural Decisions
#    for why (Fabric-CA's randomly-named key files break the static Caliper
#    networkconfig.yaml below).
export PATH="$PWD/fabric-samples/bin:$PATH"
cd fabric-samples/test-network
./network.sh up createChannel -c mychannel

# 3. Deploy the chaincode
./network.sh deployCC -ccn xai-trust-cc -ccp ../../chaincode-javascript -ccl javascript

# 4. Smoke-test with the peer CLI (see log.md for a worked example) before
#    trusting Caliper's results.
```

## Running the Caliper benchmark
```bash
cd caliper-benchmarks
npm install
npx caliper launch manager \
  --caliper-workspace ./ \
  --caliper-networkconfig networks/networkconfig.yaml \
  --caliper-benchconfig benchmarks/xai-trust-benchmark-config.yaml \
  --caliper-flow-only-test
```
This produces `caliper-benchmarks/report.html`; parse the success
rate/TPS/latency figures into `results/tables/system_cost.csv` alongside the
mock-ledger numbers (`src/experiments/run_system_cost_benchmark.py`) for the
cross-check the guideline's Section 6.2 asks for.

## Tearing down the network
```bash
cd fabric-samples/test-network
./network.sh down
```

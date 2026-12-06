#!/usr/bin/env bash
# One E7 block (P09): <orderer raft|bft> <policy default|and3> [rates...]. Brings the network up, pins resources,
# registers the model/config, runs the record and batch modes (18 measured rounds each by default), measures ledger
# growth, samples docker stats every 5 s, and tears everything down. Output: results/v2/ledger/e7/<orderer>_<policy>/
set -uo pipefail
ORD=$1; POL=$2; shift 2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
NET=$REPO/src/chain/fabric_v2/network; CAL=$REPO/src/chain/fabric_v2/caliper
OUT=$REPO/results/v2/ledger/e7/${ORD}_${POL}${E7_SUFFIX:-}
mkdir -p "$OUT"
case $POL in
  default) export EBAR_POLICY="OutOf(2,'Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')";;
  and3)    export EBAR_POLICY="AND('Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')";;
  *) echo "policy?"; exit 2;;
esac
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/block.log"; }
{ free -h; docker ps --format '{{.Names}}'; } > "$OUT/preflight.txt"
log "up $ORD policy=$EBAR_POLICY"
bash "$NET/up_${ORD}.sh" > "$OUT/up.log" 2>&1 || { log "network up FAILED"; bash "$NET/down.sh"; exit 1; }
for c in $(docker ps --format '{{.Names}}' | grep -E '^peer'); do docker update --cpus 1 --memory 1200m --memory-swap 1200m "$c" >> "$OUT/pin.log" 2>&1; done
for c in $(docker ps --format '{{.Names}}' | grep -E '^orderer'); do docker update --cpus 1 --memory 700m --memory-swap 700m "$c" >> "$OUT/pin.log" 2>&1; done
{ echo "nproc=$(nproc)"; grep -m1 'model name' /proc/cpuinfo; free -b | sed -n 2p; docker version --format '{{.Server.Version}}';
  cat "$NET/VERSIONS"; echo "policy=$EBAR_POLICY"; echo "pin=--cpus 1; peers --memory 1200m, orderers --memory 700m (adjusted once after an OOM at 700m)"; } > "$OUT/host.txt"
docker inspect $(docker ps -q) > "$OUT/docker_inspect.json"
PYTHONPATH=$REPO/src "$REPO/.venv/bin/python" "$CAL/setup_registry.py" "$OUT" >> "$OUT/block.log" 2>&1 || { log "registry setup FAILED"; bash "$NET/down.sh"; exit 1; }
( while true; do docker stats --no-stream --format '{{json .}}' | sed "s/^/$(date +%s.%N) /"; sleep 5; done ) > "$OUT/docker_stats.log" 2>/dev/null &
SAMPLER=$!
ledger() { for p in peer0.org1.example.com peer0.org2.example.com peer0.org3.example.com; do
  echo "$p $(docker exec $p du -sb /var/hyperledger/production/ledgersData 2>/dev/null | cut -f1)"; done; }
for MODE in record batch; do
  M=$OUT/$MODE; mkdir -p "$M"
  ledger > "$M/ledger_before.txt"
  (cd "$CAL" && TN=$HOME/fabric3/fabric-samples/test-network "$REPO/.venv/bin/python" make_bench.py $MODE "$M" ${RATES_ARGS:-}) >> "$OUT/block.log"
  log "caliper $MODE start"
  (cd "$CAL" && node node_modules/@hyperledger/caliper-cli/caliper.js launch manager --caliper-workspace ./ --caliper-networkconfig "$M/networkconfig.yaml" \
     --caliper-benchconfig "$M/bench.yaml" --caliper-flow-only-test --caliper-fabric-gateway-enabled \
     --caliper-report-path "$M/report.html") > "$M/caliper.log" 2>&1
  log "caliper $MODE exit $?"
  sleep 5
  ledger > "$M/ledger_after.txt"
done
kill $SAMPLER 2>/dev/null
docker ps -a --format '{{.Names}} {{.Status}}' > "$OUT/containers_end.txt"
bash "$NET/down.sh" >> "$OUT/block.log" 2>&1
log "done"

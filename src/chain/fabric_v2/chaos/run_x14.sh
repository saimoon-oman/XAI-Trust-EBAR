#!/usr/bin/env bash
# X14 (exploratory, docs/preregistration.md "X14"): run_x14.sh <raft4|bft>. Copy of run_x7.sh with modes record/signed.
# Network up with the E7 pinning (SmartBFT orderers 1,200 MiB as in E8/X5), register model/config, then for rep 1..3,
# rate in {10, 25, 50}, mode in {record, signed} (signed launches: devices enrolled before the ledger size is taken): one Caliper launch (10 s warm-up + 60 s measured, 1 worker) with ledger
# size measured before and after it. Then X14b (live signature check). Then down. Output: results/v2/ledger/x14/<orderer>/
set -uo pipefail
ORD=$1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
NET=$REPO/src/chain/fabric_v2/network; CAL=$REPO/src/chain/fabric_v2/caliper
OUT=$REPO/results/v2/ledger/x14/$ORD; mkdir -p "$OUT"
OM=$([ "$ORD" = bft ] && echo 1200m || echo 700m)
export EBAR_POLICY="OutOf(2,'Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/block.log"; }
{ free -h; docker ps --format '{{.Names}}'; } > "$OUT/preflight.txt"
log "up $ORD"
bash "$NET/up_${ORD}.sh" > "$OUT/up.log" 2>&1 || { log "network up FAILED"; bash "$NET/down.sh"; exit 1; }
for c in $(docker ps --format '{{.Names}}' | grep -E '^peer'); do docker update --cpus 1 --memory 1200m --memory-swap 1200m "$c" >> "$OUT/pin.log" 2>&1; done
for c in $(docker ps --format '{{.Names}}' | grep -E '^orderer'); do docker update --cpus 1 --memory $OM --memory-swap $OM "$c" >> "$OUT/pin.log" 2>&1; done
{ echo "nproc=$(nproc)"; grep -m1 'model name' /proc/cpuinfo; free -b | sed -n 2p; docker version --format '{{.Server.Version}}';
  cat "$NET/VERSIONS"; echo "policy=$EBAR_POLICY"; echo "pin=--cpus 1; peers 1200m; orderers $OM"; } > "$OUT/host.txt"
PYTHONPATH=$REPO/src "$REPO/.venv/bin/python" "$CAL/setup_registry.py" "$OUT" >> "$OUT/block.log" 2>&1 || { log "registry setup FAILED"; bash "$NET/down.sh"; exit 1; }
( while true; do docker stats --no-stream --format '{{json .}}' | sed "s/^/$(date +%s.%N) /"; sleep 5; done ) > "$OUT/docker_stats.log" 2>/dev/null &
SAMPLER=$!
ledger() { for p in peer0.org1.example.com peer0.org2.example.com peer0.org3.example.com; do
  echo "$p $(docker exec $p du -sb /var/hyperledger/production/ledgersData 2>/dev/null | cut -f1)"; done; }
for REP in 1 2 3; do for RATE in 10 25 50; do for MODE in record signed; do
  M=$OUT/${MODE}_r${RATE}_rep${REP}; mkdir -p "$M"
  (cd "$CAL" && TN=$HOME/fabric3/fabric-samples/test-network "$REPO/.venv/bin/python" make_bench.py $MODE "$M" --rates $RATE --reps 1 --rep-start $REP) >> "$OUT/block.log"
  if [ "$MODE" = signed ]; then PYTHONPATH=$REPO/src "$REPO/.venv/bin/python" "$REPO/tools/x14_enrol.py" $RATE $REP >> "$OUT/block.log" 2>&1 || log "enrol r$RATE rep$REP FAILED"; fi
  sleep 3; ledger > "$M/ledger_before.txt"
  log "caliper $MODE r$RATE rep$REP start"
  (cd "$CAL" && node node_modules/@hyperledger/caliper-cli/caliper.js launch manager --caliper-workspace ./ --caliper-networkconfig "$M/networkconfig.yaml" \
     --caliper-benchconfig "$M/bench.yaml" --caliper-flow-only-test --caliper-fabric-gateway-enabled \
     --caliper-report-path "$M/report.html") > "$M/caliper.log" 2>&1
  log "caliper $MODE r$RATE rep$REP exit $?"
  sleep 5; ledger > "$M/ledger_after.txt"
done; done; done
log "x14b start"
PYTHONPATH=$REPO/src "$REPO/.venv/bin/python" -m experiments.v2.x14_signed "$OUT" >> "$OUT/block.log" 2>&1; log "x14b exit $?"
kill $SAMPLER 2>/dev/null
docker ps -a --format '{{.Names}} {{.Status}}' > "$OUT/containers_end.txt"
bash "$NET/down.sh" >> "$OUT/block.log" 2>&1
log "done"

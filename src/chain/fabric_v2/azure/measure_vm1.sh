#!/usr/bin/env bash
# X13: run ON vm1 after the network is up and the Org2/Org3 nodes have moved. measure_vm1.sh <raft4|bft> <outdir>
# Registry setup, then E7 subset (record 10 and 50 tx/s, batch 50 tx/s; 3 reps; 10 s warm-up + 60 s; 1 worker), then X5.
# Ledger growth is read from the Org1 peer (vm1); every peer stores the same blocks.
set -uo pipefail
ORD=$1; OUT=$2; PHASE=${3:-all}; mkdir -p "$OUT"   # PHASE: all | caliper | x5
REPO=$HOME/XAI-Trust; CAL=$REPO/src/chain/fabric_v2/caliper; PY=$REPO/.venv/bin/python
export EBAR_POLICY="OutOf(2,'Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/block.log"; }
ok=0; for i in 1 2 3 4 5 6 7 8; do   # the moved peers must rejoin gossip before discovery can satisfy OutOf(2)
  PYTHONPATH=$REPO/src $PY "$CAL/setup_registry.py" "$OUT" >> "$OUT/block.log" 2>&1 && { ok=1; log "registry setup ok (try $i)"; break; }
  sleep 20; done
[ $ok = 1 ] || { log "registry setup FAILED"; exit 1; }
ledger() { echo "peer0.org1.example.com $(docker exec peer0.org1.example.com du -sb /var/hyperledger/production/ledgersData | cut -f1)"; }
( while true; do docker stats --no-stream --format '{{json .}}' | sed "s/^/$(date +%s.%N) /"; sleep 5; done ) > "$OUT/docker_stats_vm1.log" 2>/dev/null &
SAMPLER=$!
[ "$PHASE" = x5 ] || for REP in 1 2 3; do for SPEC in record:10 record:50 batch:50; do
  MODE=${SPEC%:*}; RATE=${SPEC#*:}; M=$OUT/${MODE}_r${RATE}_rep${REP}; mkdir -p "$M"
  (cd "$CAL" && TN=$HOME/fabric3/fabric-samples/test-network $PY make_bench.py $MODE "$M" --rates $RATE --reps 1 --rep-start $REP) >> "$OUT/block.log" 2>&1
  sleep 3; ledger > "$M/ledger_before.txt"
  log "caliper $MODE r$RATE rep$REP start"
  (cd "$CAL" && node node_modules/@hyperledger/caliper-cli/caliper.js launch manager --caliper-workspace ./ --caliper-networkconfig "$M/networkconfig.yaml" \
     --caliper-benchconfig "$M/bench.yaml" --caliper-flow-only-test --caliper-fabric-gateway-enabled \
     --caliper-report-path "$M/report.html") > "$M/caliper.log" 2>&1
  log "caliper $MODE r$RATE rep$REP exit $?"
  sleep 5; ledger > "$M/ledger_after.txt"
done; done
if [ "$PHASE" != caliper ]; then
log "x5 start"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$REPO/src $PY -m experiments.v2.x5_pipeline --consensus "$ORD" > "$OUT/x5_run.log" 2>&1
log "x5 exit $?"
cp -r "$REPO/results/v2/ledger/x5/$ORD" "$OUT/x5" 2>/dev/null
fi
kill $SAMPLER 2>/dev/null
docker ps -a --format '{{.Names}} {{.Status}}' > "$OUT/containers_end_vm1.txt"
log "measure done"

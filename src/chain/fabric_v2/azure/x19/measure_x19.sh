#!/usr/bin/env bash
# X19: run ON vm1c after the network is up and the Org2/Org3 nodes have moved.  measure_x19.sh <raft4|bft> <outdir> <perf|fail>
# perf: per-record mode at 10, 50, 100, 200 tx/s, 3 reps, 10 s warm-up + 60 s, 1 Caliper worker, OutOf(2).
# fail: per-record mode at 25 tx/s for 180 s (10 s warm-up); writes caliper_started, the laptop's fail_driver.sh stops
#       vm3c at +60 s and starts it at +120 s; afterwards peer0.org3 must reach peer0.org1's height and block hash.
set -uo pipefail
ORD=$1; OUT=$2; PHASE=${3:-perf}; mkdir -p "$OUT"
REPO=$HOME/XAI-Trust; CAL=$REPO/src/chain/fabric_v2/caliper; PY=$REPO/.venv/bin/python; TN=$HOME/fabric3/fabric-samples/test-network
export EBAR_POLICY="OutOf(2,'Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')"
log() { echo "$(date -u +%FT%T.%3NZ) $*" | tee -a "$OUT/block.log"; }
ok=0; for i in 1 2 3 4 5 6 7 8; do
  PYTHONPATH=$REPO/src $PY "$CAL/setup_registry.py" "$OUT" >> "$OUT/block.log" 2>&1 && { ok=1; log "registry setup ok (try $i)"; break; }
  sleep 20; done
[ $ok = 1 ] || { log "registry setup FAILED"; exit 1; }
ledger() { echo "peer0.org1.example.com $(docker exec peer0.org1.example.com du -sb /var/hyperledger/production/ledgersData | cut -f1)"; }
info() {  # <org 1|3> -> "height hash" of ebarchannel at that org's peer (Org3 via the forwarded port)
  (set +u; cd "$TN" && export PATH=$HOME/fabric3/fabric-samples/bin:$PATH FABRIC_CFG_PATH=$HOME/fabric3/fabric-samples/config \
     && . scripts/envVar.sh >/dev/null 2>&1 && setGlobals $1 >/dev/null 2>&1 \
     && timeout 20 peer channel getinfo -c ebarchannel 2>/dev/null | sed -n 's/^Blockchain info: //p' \
     | python3 -c 'import json,sys; d=json.loads(sys.stdin.read() or "{}"); print(d.get("height","NA"), d.get("currentBlockHash","NA"))')
}
run() {  # run <rate> <rep> <main s>
  local RATE=$1 REP=$2 MAIN=$3 M=$OUT/record_r$1_rep$2; mkdir -p "$M"
  (cd "$CAL" && TN=$TN $PY make_bench.py record "$M" --rates $RATE --reps 1 --rep-start $REP --main $MAIN) >> "$OUT/block.log" 2>&1
  sleep 3; ledger > "$M/ledger_before.txt"
  log "caliper record r$RATE rep$REP start"; date -u +%s.%N > "$OUT/caliper_started"
  (cd "$CAL" && node node_modules/@hyperledger/caliper-cli/caliper.js launch manager --caliper-workspace ./ --caliper-networkconfig "$M/networkconfig.yaml" \
     --caliper-benchconfig "$M/bench.yaml" --caliper-flow-only-test --caliper-fabric-gateway-enabled \
     --caliper-report-path "$M/report.html") > "$M/caliper.log" 2>&1
  log "caliper record r$RATE rep$REP exit $?"
  sleep 5; ledger > "$M/ledger_after.txt"
}
( while true; do docker stats --no-stream --format '{{json .}}' | sed "s/^/$(date +%s.%N) /"; sleep 5; done ) > "$OUT/docker_stats_vm1.log" 2>/dev/null &
SAMPLER=$!
if [ "$PHASE" = perf ]; then
  for REP in 1 2 3; do for RATE in 10 50 100 200; do run $RATE $REP 60; done; done
elif [ "$PHASE" = fail ]; then
  log "heights before: org1 $(info 1) | org3 $(info 3)"
  run 25 1 180
  for k in $(seq 1 30); do   # recovery: up to 300 s after the round, every 10 s
    a=$(info 1); b=$(info 3); echo "$(date -u +%FT%TZ) org1 $a | org3 $b" >> "$OUT/recovery.log"
    [ -n "$a" ] && [ "$a" = "$b" ] && [ "${a%% *}" != NA ] && { log "org3 caught up: $b (check $k)"; break; }
    sleep 10; done
  log "heights after: org1 $(info 1) | org3 $(info 3)"
fi
kill $SAMPLER 2>/dev/null
docker ps -a --format '{{.Names}} {{.Status}}' > "$OUT/containers_end_vm1.txt"
log "measure done"

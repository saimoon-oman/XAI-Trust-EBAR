#!/usr/bin/env bash
# X22 (exploratory, docs/preregistration.md "X22"): run_x22.sh <L|W>
# Laptop SmartBFT-4 with the X7 pinning. Arm W adds 38 ms netem delay on every orderer's eth0. Rounds: per-record,
# 1 worker, 10 s warm-up + 60 s, rates 10 50 100 200 for rep 1 and 2, then 4 probes at 10 tx/s. Heights of 3 peers and
# 4 orderers every 5 s, docker stats, and full container logs at the end. Output: results/v2/ledger/x22/<arm>/
set -uo pipefail
ARM=$1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
NET=$REPO/src/chain/fabric_v2/network; CAL=$REPO/src/chain/fabric_v2/caliper; PY=$REPO/.venv/bin/python
TN=$HOME/fabric3/fabric-samples/test-network
OUT=$REPO/results/v2/ledger/x22/$ARM; mkdir -p "$OUT"
export EBAR_POLICY="OutOf(2,'Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')"
log() { echo "$(date -u +%FT%T.%3NZ) $*" | tee -a "$OUT/block.log"; }
{ free -h; docker ps --format '{{.Names}}'; } > "$OUT/preflight.txt"
log "arm $ARM up bft"
bash "$NET/up_bft.sh" > "$OUT/up.log" 2>&1 || { log "network up FAILED"; bash "$NET/down.sh"; exit 1; }
for c in $(docker ps --format '{{.Names}}' | grep -E '^(peer|orderer)'); do
  docker update --cpus 1 --memory 1200m --memory-swap 1200m "$c" >> "$OUT/pin.log" 2>&1; done
{ echo "arm=$ARM"; echo "nproc=$(nproc)"; grep -m1 'model name' /proc/cpuinfo; free -b | sed -n 2p
  docker version --format '{{.Server.Version}}'; cat "$NET/VERSIONS"; echo "policy=$EBAR_POLICY"
  echo "pin=--cpus 1; peers and orderers 1200m"; grep -A14 'SmartBFT:' "$TN/bft-config/configtx.yaml"; } > "$OUT/host.txt"
PYTHONPATH=$REPO/src $PY "$CAL/setup_registry.py" "$OUT" >> "$OUT/block.log" 2>&1 || { log "registry setup FAILED"; bash "$NET/down.sh"; exit 1; }
ORDS="orderer.example.com orderer2.example.com orderer3.example.com orderer4.example.com"
if [ "$ARM" = W ]; then
  for o in $ORDS; do docker run --rm --net container:$o --cap-add NET_ADMIN xai-netem qdisc add dev eth0 root netem delay 38ms \
    >> "$OUT/netem.log" 2>&1; echo "$o rc=$?" >> "$OUT/netem.log"; done
  docker exec orderer.example.com sh -c 'ping -c 5 orderer2.example.com 2>&1 | tail -1' >> "$OUT/netem.log" 2>&1 || true
  log "netem 38ms on all orderers"
fi
heights() {  # one line: unix_time p1 p2 p3 o1 o2 o3 o4
  (set +u; cd "$TN" && export PATH=$HOME/fabric3/fabric-samples/bin:$PATH FABRIC_CFG_PATH=$HOME/fabric3/fabric-samples/config
   . scripts/envVar.sh >/dev/null 2>&1
   line="$(date +%s.%N)"
   for o in 1 2 3; do setGlobals $o >/dev/null 2>&1
     h=$(timeout 8 peer channel getinfo -c ebarchannel 2>/dev/null | sed -n 's/^Blockchain info: //p' \
         | python3 -c 'import json,sys; print(json.loads(sys.stdin.read() or "{}").get("height","NA"))' 2>/dev/null)
     line="$line ${h:-NA}"; done
   for spec in orderer:7053 orderer2:7055 orderer3:7057 orderer4:7059; do n=${spec%:*}; p=${spec#*:}
     d=$TN/organizations/ordererOrganizations/example.com/orderers/$n.example.com/tls
     h=$(timeout 8 osnadmin channel list --channelID ebarchannel -o localhost:$p --ca-file "$ORDERER_CA" \
         --client-cert $d/server.crt --client-key $d/server.key 2>/dev/null | sed -n '/^{/,$p' \
         | python3 -c 'import json,sys; print(json.loads(sys.stdin.read() or "{}").get("height","NA"))' 2>/dev/null)
     line="$line ${h:-NA}"; done
   echo "$line")
}
heights > "$OUT/heights_probe.txt"
( while true; do heights; sleep 4; done ) > "$OUT/heights.log" 2>/dev/null &
HS=$!
( while true; do docker stats --no-stream --format '{{json .}}' | sed "s/^/$(date +%s.%N) /"; sleep 5; done ) > "$OUT/docker_stats.log" 2>/dev/null &
SS=$!
ledger() { echo "peer0.org1.example.com $(docker exec peer0.org1.example.com du -sb /var/hyperledger/production/ledgersData | cut -f1)"; }
run() {  # run <rate> <rep label> <tag>; rep labels are unique per rate so every round uses fresh UAV ids
  local RATE=$1 REP=$2 TAG=$3 M=$OUT/$3; mkdir -p "$M"
  (cd "$CAL" && TN=$TN $PY make_bench.py record "$M" --rates $RATE --reps 1 --rep-start $REP --main 60) >> "$OUT/block.log" 2>&1
  sleep 3; ledger > "$M/ledger_before.txt"
  log "caliper $TAG r$RATE start"
  (cd "$CAL" && node node_modules/@hyperledger/caliper-cli/caliper.js launch manager --caliper-workspace ./ --caliper-networkconfig "$M/networkconfig.yaml" \
     --caliper-benchconfig "$M/bench.yaml" --caliper-flow-only-test --caliper-fabric-gateway-enabled \
     --caliper-report-path "$M/report.html") > "$M/caliper.log" 2>&1
  log "caliper $TAG r$RATE exit $?"
  sleep 5; ledger > "$M/ledger_after.txt"
}
for REP in 1 2; do for RATE in 10 50 100 200; do run $RATE $REP record_r${RATE}_rep$REP; done; done
for K in 1 2 3 4; do run 10 $((K+2)) probe$K; done   # probes: r10 rep 3..6
kill $HS $SS 2>/dev/null
docker ps -a --format '{{.Names}} {{.Status}}' > "$OUT/containers_end.txt"
mkdir -p "$OUT/logs"
for c in $(docker ps -a --format '{{.Names}}' | grep -E '^(peer|orderer)'); do
  docker logs --timestamps "$c" > "$OUT/logs/$c.log" 2>&1
  docker inspect -f '{{.Name}} restarts={{.RestartCount}} oom={{.State.OOMKilled}} status={{.State.Status}}' "$c" >> "$OUT/inspect.txt"
done
bash "$NET/down.sh" >> "$OUT/block.log" 2>&1
log "done"

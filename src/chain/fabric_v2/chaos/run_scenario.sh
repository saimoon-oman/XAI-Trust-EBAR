#!/usr/bin/env bash
# One E8 run (P09.6): run_scenario.sh <orderer raft4|bft> <scenario> <rep> <block_dir>
# Timeline: 10 s warm-up, then a 240 s measured round at 50 TPS (per-record RecordDecision, default policy):
# 60 s baseline -> fault 60 s -> heal -> 120 s observe. Fault/heal wall-clock times go to faults.json.
# Scenarios: N1 netem delay 100ms±20ms on all peers; N2a / N2b netem loss 1% / 5% on all peers;
# N3 peer0.org3 disconnected; N4f / N4l one Raft follower / the Raft leader disconnected (BFT: N4 = orderer4);
# N5 two of four BFT orderers (orderer3, orderer4) disconnected (quorum loss, expected stall).
set -uo pipefail
ORD=$1; SC=$2; REP=$3; BLOCK=$4
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CAL=$REPO/src/chain/fabric_v2/caliper
RUN=$BLOCK/${SC}_rep${REP}; mkdir -p "$RUN"
NETW=$(docker inspect peer0.org1.example.com --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}}{{end}}')
PEERS="peer0.org1.example.com peer0.org2.example.com peer0.org3.example.com"
now() { date +%s.%N; }
leader() {  # current Raft leader container (consenter id -> orderer name), from the most recent log line
  local id; id=$(docker logs orderer2.example.com 2>&1 | grep -o 'Raft leader changed: [0-9]* -> [0-9]*' | tail -1 | awk '{print $NF}')
  case $id in 1) echo orderer.example.com;; 2) echo orderer2.example.com;; 3) echo orderer3.example.com;; 4) echo orderer4.example.com;; esac; }
netem() { for p in $PEERS; do docker run --rm --net container:$p --cap-add NET_ADMIN xai-netem "$@" >/dev/null 2>&1; done; }
case $SC in
  N1)  TARGETS=""; FAULT() { netem qdisc add dev eth0 root netem delay 100ms 20ms; }; HEAL() { netem qdisc del dev eth0 root; };;
  N2a) TARGETS=""; FAULT() { netem qdisc add dev eth0 root netem loss 1%; }; HEAL() { netem qdisc del dev eth0 root; };;
  N2b) TARGETS=""; FAULT() { netem qdisc add dev eth0 root netem loss 5%; }; HEAL() { netem qdisc del dev eth0 root; };;
  N3)  TARGETS="peer0.org3.example.com";;
  N4f) L=$(leader); for o in orderer2.example.com orderer3.example.com orderer4.example.com orderer.example.com; do [ "$o" != "$L" ] && { TARGETS=$o; break; }; done;;
  N4l) TARGETS=$(leader);;
  N4)  TARGETS="orderer4.example.com";;
  N5)  TARGETS="orderer3.example.com orderer4.example.com";;
  *) echo "unknown scenario $SC"; exit 2;;
esac
if [ -n "${TARGETS}" ]; then
  FAULT() { for c in $TARGETS; do docker network disconnect "$NETW" "$c"; done; }
  HEAL()  { for c in $TARGETS; do docker network connect "$NETW" "$c"; done; }
fi
cp "$BLOCK/host.txt" "$RUN/" 2>/dev/null
(cd "$CAL" && "$REPO/.venv/bin/python" make_bench.py record "$RUN" --rates 50 --reps 1 --main 240 --warm 10) > /dev/null
sed -i "s#setup: .*#setup: $BLOCK/setup.json#; s#label: record_r50_rep1#label: ${SC}_rep${REP}#; s#label: warm_record_r50_rep1#label: warm_${SC}_rep${REP}#" "$RUN/bench.yaml"
docker inspect $(docker ps -q) > "$RUN/docker_inspect.json"
(cd "$CAL" && node node_modules/@hyperledger/caliper-cli/caliper.js launch manager --caliper-workspace ./ \
   --caliper-networkconfig "$RUN/networkconfig.yaml" --caliper-benchconfig "$RUN/bench.yaml" --caliper-flow-only-test \
   --caliper-fabric-gateway-enabled --caliper-report-path "$RUN/report.html") > "$RUN/caliper.log" 2>&1 &
CPID=$!
# the measured round starts after the warm-up; wait for its first log line, then 60 s baseline
until grep -q "Started round [0-9]* (${SC}_rep${REP})" "$RUN/caliper.log" 2>/dev/null || ! kill -0 $CPID 2>/dev/null; do sleep 1; done
T_ROUND=$(now); sleep 60
T_FAULT=$(now); FAULT; T_FAULT_DONE=$(now)
sleep 60
T_HEAL=$(now); HEAL; T_HEAL_DONE=$(now)
wait $CPID; RC=$?
printf '{"orderer":"%s","scenario":"%s","rep":%s,"targets":"%s","t_round_seen":%s,"t_fault":%s,"t_fault_done":%s,"t_heal":%s,"t_heal_done":%s,"caliper_rc":%s}\n' \
  "$ORD" "$SC" "$REP" "${TARGETS:-all peers (netem)}" "$T_ROUND" "$T_FAULT" "$T_FAULT_DONE" "$T_HEAL" "$T_HEAL_DONE" "$RC" > "$RUN/faults.json"
sleep 20   # let a stalled network settle before the next run

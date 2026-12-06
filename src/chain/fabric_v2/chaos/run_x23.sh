#!/usr/bin/env bash
# X23 (exploratory, docs/preregistration.md "X23"): run_x23.sh <W2|C>
# The X22 arm W setup (laptop SmartBFT-4, X7 pinning, 38 ms netem on every orderer's eth0, same logging).
# W2: X22 arm W sequence, then (only if the stall is reproduced) R-one: restart the lowest orderer, 60 s, 2 probes,
#     and R-all (only if R-one fails): restart all orderers, 60 s, 2 probes. netem is re-applied after each restart.
# C:  same sequence with every offered rate capped at 50 tx/s, then 4 probes.
# Output: results/v2/ledger/x23/<arm>/
set -uo pipefail
ARM=$1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
NET=$REPO/src/chain/fabric_v2/network; CAL=$REPO/src/chain/fabric_v2/caliper; PY=$REPO/.venv/bin/python
TN=$HOME/fabric3/fabric-samples/test-network
case "$ARM" in W2|C) ;; *) echo "arm must be W2 or C"; exit 2;; esac
OUT=$REPO/results/v2/ledger/x23/$ARM; mkdir -p "$OUT"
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
netem() {  # netem <orderer>...
  for o in "$@"; do docker run --rm --net container:$o --cap-add NET_ADMIN xai-netem qdisc replace dev eth0 root netem delay 38ms \
    >> "$OUT/netem.log" 2>&1; echo "$(date -u +%FT%T) $o rc=$?" >> "$OUT/netem.log"; done
}
netem $ORDS
docker run --rm --net container:orderer.example.com --cap-add NET_ADMIN xai-netem qdisc show dev eth0 >> "$OUT/netem.log" 2>&1
log "netem 38ms on all orderers"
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
  sleep 3; ledger > "$M/ledger_before.txt"; heights > "$M/h_before.txt"
  log "caliper $TAG r$RATE start"
  (cd "$CAL" && node node_modules/@hyperledger/caliper-cli/caliper.js launch manager --caliper-workspace ./ --caliper-networkconfig "$M/networkconfig.yaml" \
     --caliper-benchconfig "$M/bench.yaml" --caliper-flow-only-test --caliper-fabric-gateway-enabled \
     --caliper-report-path "$M/report.html") > "$M/caliper.log" 2>&1
  log "caliper $TAG r$RATE exit $?"
  heights > "$M/h_after.txt"; sleep 5; ledger > "$M/ledger_after.txt"
}
stalled() {  # stalled <tag>: exit 0 if >= 90 % failed and no peer grew (X22 reading (a))
  $PY - "$OUT/$1" <<'PY'
import re, sys
from pathlib import Path
d = Path(sys.argv[1]); s = f = None
for line in (d / "caliper.log").read_text(errors="replace").splitlines():
    m = re.match(r"^\| (record_r\d+_rep\d+)\s+\| (\d+)\s+\| (\d+)\s+\|", line)
    if m: s, f = int(m.group(2)), int(m.group(3))
b = (d / "h_before.txt").read_text().split()[1:4]; a = (d / "h_after.txt").read_text().split()[1:4]
grew = any(x != "NA" and y != "NA" and int(y) > int(x) for x, y in zip(b, a))
st = s is not None and s + f > 0 and f / (s + f) >= 0.9 and not grew
print(f"{d.name}: succ={s} fail={f} peer_grew={grew} stalled={st}")
sys.exit(0 if st else 1)
PY
}
ONAMES=(orderer.example.com orderer2.example.com orderer3.example.com orderer4.example.com)
cap() { if [ "$ARM" = C ] && [ "$1" -gt 50 ]; then echo 50; else echo "$1"; fi; }
# capped rounds in arm C get rep labels 11, 12 (was 100 tx/s) and 21, 22 (was 200 tx/s) so their UAV ids stay fresh
replab() { if [ "$ARM" = C ] && [ "$1" -gt 50 ]; then echo $(( $1 / 10 + $2 )); else echo "$2"; fi; }
for REP in 1 2; do for RATE in 10 50 100 200; do run $(cap $RATE) $(replab $RATE $REP) record_r${RATE}_rep$REP; done; done
NST=0
for K in 1 2 3 4; do run 10 $((K+2)) probe$K; stalled probe$K >> "$OUT/block.log" 2>&1 && NST=$((NST+1)); done
log "stalled probes: $NST"
recover() {  # recover <tag> <orderer>...: restart, re-apply netem, wait 60 s, two probes at fresh rep labels
  local TAG=$1; shift
  log "$TAG restart $*"; heights >> "$OUT/recovery_heights.txt"
  docker restart "$@" >> "$OUT/block.log" 2>&1; netem "$@"; sleep 60
  heights >> "$OUT/recovery_heights.txt"
  local OK=1
  for K in 1 2; do run 10 $((K+${RBASE})) ${TAG}_probe$K; stalled ${TAG}_probe$K >> "$OUT/block.log" 2>&1
    $PY - "$OUT/${TAG}_probe$K" <<'PY' >> "$OUT/block.log" 2>&1 && OK=2
import re, sys
from pathlib import Path
d = Path(sys.argv[1]); s = f = None
for line in (d / "caliper.log").read_text(errors="replace").splitlines():
    m = re.match(r"^\| (record_r\d+_rep\d+)\s+\| (\d+)\s+\| (\d+)\s+\|", line)
    if m: s, f = int(m.group(2)), int(m.group(3))
b = (d / "h_before.txt").read_text().split()[1:4]; a = (d / "h_after.txt").read_text().split()[1:4]
allgrew = all(x != "NA" and y != "NA" and int(y) > int(x) for x, y in zip(b, a))
ok = s is not None and s + f > 0 and f / (s + f) < 0.1 and allgrew
print(f"{d.name}: cleared={ok}")
sys.exit(0 if ok else 1)
PY
  done
  RBASE=$((RBASE+2))
  [ $OK = 2 ]
}
RBASE=6
if [ "$ARM" = W2 ] && [ $NST -ge 1 ]; then
  H=($(heights)); LOW=0; LV=999999999
  for i in 0 1 2 3; do v=${H[$((i+4))]}; [ "$v" = NA ] && v=-1; if [ "$v" -lt "$LV" ]; then LV=$v; LOW=$i; fi; done
  if recover rone ${ONAMES[$LOW]}; then log "R-one cleared the stall"
  else log "R-one did not clear the stall"
    if recover rall "${ONAMES[@]}"; then log "R-all cleared the stall"; else log "R-all did not clear the stall"; fi
  fi
fi
kill $HS $SS 2>/dev/null
docker ps -a --format '{{.Names}} {{.Status}}' > "$OUT/containers_end.txt"
mkdir -p "$OUT/logs"
for c in $(docker ps -a --format '{{.Names}}' | grep -E '^(peer|orderer)'); do
  docker logs --timestamps "$c" > "$OUT/logs/$c.log" 2>&1
  docker inspect -f '{{.Name}} restarts={{.RestartCount}} oom={{.State.OOMKilled}} status={{.State.Status}}' "$c" >> "$OUT/inspect.txt"
done
bash "$NET/down.sh" >> "$OUT/block.log" 2>&1
log "done"

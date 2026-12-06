#!/usr/bin/env bash
# E8 block (P09.6): run_e8_block.sh <raft4|bft> [reps=3]. Network up + pinning + registry, every scenario x reps, down.
set -uo pipefail
ORD=$1; REPS=${2:-3}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
NET=$REPO/src/chain/fabric_v2/network
OUT=$REPO/results/v2/ledger/e8/${ORD}${E8_SUFFIX:-}; mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/block.log"; }
docker image inspect xai-netem >/dev/null 2>&1 || docker build -q -t xai-netem -f "$REPO/src/chain/fabric_v2/chaos/Dockerfile.netem" "$REPO/src/chain/fabric_v2/chaos" >> "$OUT/block.log" 2>&1
if [ "$ORD" = raft4 ]; then SCEN=${SCEN:-"N1 N2a N2b N3 N4f N4l"}; else SCEN=${SCEN:-"N1 N2a N2b N3 N4 N5"}; fi
log "up $ORD"
bash "$NET/up_${ORD}.sh" > "$OUT/up.log" 2>&1 || { log "network up FAILED"; bash "$NET/down.sh"; exit 1; }
for c in $(docker ps --format '{{.Names}}' | grep -E '^peer'); do docker update --cpus 1 --memory 1200m --memory-swap 1200m "$c" >> "$OUT/pin.log" 2>&1; done
for c in $(docker ps --format '{{.Names}}' | grep -E '^orderer'); do docker update --cpus 1 --memory ${ORD_MEM:-700m} --memory-swap ${ORD_MEM:-700m} "$c" >> "$OUT/pin.log" 2>&1; done
{ echo "nproc=$(nproc)"; grep -m1 'model name' /proc/cpuinfo; free -b | sed -n 2p; docker version --format '{{.Server.Version}}';
  cat "$NET/VERSIONS"; echo "policy=OutOf(2,Org1,Org2,Org3) (default)"; echo "pin=--cpus 1; peers --memory 1200m, orderers --memory ${ORD_MEM:-700m}"; } > "$OUT/host.txt"
PYTHONPATH=$REPO/src "$REPO/.venv/bin/python" "$REPO/src/chain/fabric_v2/caliper/setup_registry.py" "$OUT" >> "$OUT/block.log" 2>&1 || { log "registry FAILED"; bash "$NET/down.sh"; exit 1; }
for rep in $(seq ${REP_FROM:-1} $REPS); do for sc in $SCEN; do
  log "run $sc rep$rep"; bash "$REPO/src/chain/fabric_v2/chaos/run_scenario.sh" "$ORD" "$sc" "$rep" "$OUT"; log "done $sc rep$rep"
  if [ -n "${SAVE_ORD_LOGS:-}" ]; then   # X4 diagnostic: orderer logs + memory after every run
    mkdir -p "$OUT/${sc}_rep${rep}/orderer_logs"
    for c in $(docker ps -a --format '{{.Names}}' | grep -E '^orderer'); do docker logs "$c" 2>&1 | gzip > "$OUT/${sc}_rep${rep}/orderer_logs/${c%%.*}.log.gz"; done
    docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' | grep -E '^(orderer|peer)' > "$OUT/${sc}_rep${rep}/mem_after.txt"
  fi
done; done
bash "$NET/down.sh" >> "$OUT/block.log" 2>&1
log "block done"

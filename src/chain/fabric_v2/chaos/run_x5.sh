#!/usr/bin/env bash
# X5 (exploratory): run_x5.sh <raft4|bft>. Network up with the E7/E8 pinning, 1,000 audited decisions, down.
set -uo pipefail
ORD=$1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; NET=$REPO/src/chain/fabric_v2/network
OUT=$REPO/results/v2/ledger/x5/$ORD; mkdir -p "$OUT"
OM=$([ "$ORD" = bft ] && echo 1200m || echo 700m)   # as in E8: SmartBFT orderers 1200 MiB, Raft orderers 700 MiB
bash "$NET/up_${ORD}.sh" > "$OUT/up.log" 2>&1 || { echo "network up FAILED"; bash "$NET/down.sh"; exit 1; }
for c in $(docker ps --format '{{.Names}}' | grep -E '^peer'); do docker update --cpus 1 --memory 1200m --memory-swap 1200m "$c" > /dev/null; done
for c in $(docker ps --format '{{.Names}}' | grep -E '^orderer'); do docker update --cpus 1 --memory $OM --memory-swap $OM "$c" > /dev/null; done
echo "pin=--cpus 1; peers 1200m; orderers $OM" > "$OUT/host.txt"; nproc >> "$OUT/host.txt"; grep -m1 'model name' /proc/cpuinfo >> "$OUT/host.txt"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$REPO/src "$REPO/.venv/bin/python" -m experiments.v2.x5_pipeline --consensus "$ORD" > "$OUT/run.log" 2>&1; rc=$?
bash "$NET/down.sh" >> "$OUT/run.log" 2>&1
echo "x5 $ORD rc=$rc"; exit $rc

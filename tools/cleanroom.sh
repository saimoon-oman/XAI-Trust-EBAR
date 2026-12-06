#!/usr/bin/env bash
# P13.2 clean-room reproduction: rebuild the ML image from scratch (no layer cache), then run
# `make test verify-data smoke figures numbers` inside it against the repository (mounted), and record timings.
# Smoke output goes to /tmp inside the container so committed smoke results are never overwritten.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$REPO/results/v2/raw/p13}"
mkdir -p "$OUT"
LOG="$OUT/cleanroom.log"
: > "$LOG"
t0=$(date +%s)
docker build --no-cache -f "$REPO/Dockerfile.ml" -t xai-trust-ml:cleanroom "$REPO" >> "$LOG" 2>&1
rc_build=$?
t1=$(date +%s)
echo "build rc=$rc_build seconds=$((t1 - t0))" | tee -a "$LOG"
[ $rc_build -eq 0 ] || exit 1
for target in test verify-data smoke figures numbers; do
  s=$(date +%s)
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp -v "$REPO:/work" -w /work \
    xai-trust-ml:cleanroom make "$target" PYTHON=python SMOKE_OUT=/tmp/smoke >> "$LOG" 2>&1
  rc=$?
  echo "$target rc=$rc seconds=$(( $(date +%s) - s ))" | tee -a "$LOG"
done
docker run --rm xai-trust-ml:cleanroom python -c "import sys, numpy, sklearn, torch; print(sys.version.split()[0], numpy.__version__, sklearn.__version__, torch.__version__)" | tee -a "$LOG"

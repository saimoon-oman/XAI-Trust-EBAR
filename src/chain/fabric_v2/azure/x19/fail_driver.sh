#!/usr/bin/env bash
# X19b, from the laptop: wait for the first measured submission on vm1c, power off vm3c at +60 s (Azure API, no guest
# shutdown), start it at +120 s, then start its Fabric containers again. Event times (UTC epoch) -> $OUT/fail_events.log.
# fail_driver.sh <OUT> <remote out dir on vm1c> <ssh_config>
set -uo pipefail
OUT=$1; RDIR=$2; C=$3; AZ=${AZ:-$HOME/.azcli/bin/az}; RG=xai-trust-x19
ev() { echo "$(date -u +%s.%N) $*" | tee -a "$OUT/fail_events.log"; }
# t0 = start of the MEASURED round: the workload writes the warm-up round's latency file when the warm-up ends, and
# Caliper starts the measured round right after (latency files are written only at the end of a round). The earlier
# version timed from Caliper's launch, which put the outage 45 s, not 60 s, into the measured window (first raft4 run,
# archived). The exact offset of each event from the first measured submission is computed afterwards (x19_table.py).
T_START=$(date -u +%s)   # only a warm-up file written after the driver started counts
# One blocking ssh call: vm1c polls every 0.2 s and prints its own clock when the file appears (laptop-vm1c skew was
# 0.05 s). A poll loop with one ssh connection per try was 18 s late (third raft4 attempt, archived).
t0=$(ssh -F "$C" vm1c "for i in \$(seq 1 6000); do f=\$(find $RDIR/record_r25_rep1/lat -name 'warm_record_r25_rep1.w*.lat.jsonl' -newermt @$T_START 2>/dev/null | head -1); [ -n \"\$f\" ] && { date -u +%s.%N; exit 0; }; sleep 0.2; done; exit 1")
[ -n "${t0:-}" ] || { ev "no measured round seen"; exit 1; }
ev "measured_start_seen $t0"
wait_until() { while (( $(date +%s) < ${1%.*} )); do sleep 1; done; }
wait_until $(( ${t0%.*} + 60 )); ev "stop vm3c requested"
$AZ vm stop -g $RG -n vm3c --skip-shutdown -o none; ev "stop vm3c done"
wait_until $(( ${t0%.*} + 120 )); ev "start vm3c requested"
$AZ vm start -g $RG -n vm3c -o none; ev "start vm3c done"
for i in $(seq 1 30); do ssh -F "$C" vm3c true 2>/dev/null && break; sleep 5; done
ssh -F "$C" vm3c "docker start orderer3.example.com peer0.org3.example.com" >> "$OUT/fail_events.log" 2>&1
ev "containers started on vm3c"
ssh -F "$C" vm3c "for c in peer0.org3.example.com orderer3.example.com; do docker inspect -f '{{.Name}} {{.State.Running}} {{.State.StartedAt}}' \$c; done" >> "$OUT/fail_events.log" 2>&1

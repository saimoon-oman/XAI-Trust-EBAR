#!/usr/bin/env bash
# X13 (exploratory, docs/preregistration.md "X13"): one block = one layout x one orderer, run from the laptop.
#   x13_block.sh <layout A|B> <raft4|bft>
# Needs: ssh_config (vm1..vm3), provision.sh done, fabric3 + repo synced, swarm.sh done (overlay fabric_test).
set -uo pipefail
LAY=$1; ORD=$2; PHASE=${3:-all}   # PHASE: all | caliper | x5
# layout C = X19 (three regions, 4-vCPU VMs; ssh_config in x19/; PHASE perf | fail | x5)
H1=vm1; XR=x13; MEAS=measure_vm1.sh
case $LAY in A) H2=vm2; H3=vm3 ;; B) H2=vm2b; H3=vm3b ;; C) H1=vm1c; H2=vm2c; H3=vm3c; XR=x19; MEAS=x19/measure_x19.sh ;;
  *) echo "layout A, B or C"; exit 2 ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../../.." && pwd)"
C=$HERE/ssh_config; [ "$LAY" = C ] && C=$HERE/x19/ssh_config; on() { local h=$1; shift; ssh -F "$C" "$h" "$@"; }
SUF=$([ "$PHASE" = all ] && echo "" || echo "_$PHASE")
OUT=$REPO/results/v2/ledger/$XR/$LAY/$ORD$SUF; mkdir -p "$OUT"
RDIR=XAI-Trust/results/v2/ledger/$XR/$LAY/$ORD$SUF
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/orchestrator.log"; }
IP1=$(on $H1 "hostname -I | awk '{print \$1}'"); IP2=$(on $H2 "hostname -I | awk '{print \$1}'"); IP3=$(on $H3 "hostname -I | awk '{print \$1}'")
OM=$([ "$ORD" = bft ] && echo 1200m || echo 700m)
TNR='$HOME/fabric3/fabric-samples/test-network'
remote_down() { for h in $H2 $H3; do on $h 'ids=$(docker ps -aq --filter name=example.com; docker ps -aq --filter name=dev-peer); [ -n "$ids" ] && docker rm -f $ids >/dev/null; docker volume ls -q | grep -E "example.com" | xargs -r docker volume rm >/dev/null; docker images -q --filter "reference=dev-peer*" | xargs -r docker rmi -f >/dev/null; echo "$(hostname) clean"'; done; }
# --- 0. RTT between VMs
for pair in "$H1 $IP2" "$H1 $IP3" "$H2 $IP3"; do set -- $pair; on $1 "ping -q -c 100 -i 0.2 $2 | tail -1" | sed "s/^/$1->$2 /"; done > "$OUT/rtt.txt"
log "rtt $(tr '\n' ';' < "$OUT/rtt.txt")"
# --- 1. clean, then the unchanged single-host bring-up on vm1
remote_down >> "$OUT/orchestrator.log" 2>&1
on $H1 "pkill -x socat; true"   # forwards left by an interrupted block would hold the moved nodes' ports
log "up $ORD on vm1"
on $H1 "bash XAI-Trust/src/chain/fabric_v2/network/up_${ORD}.sh" > "$OUT/up.log" 2>&1 || { log "network up FAILED"; exit 1; }
# --- 2. move nodes: orderer2 + peer0.org2 -> vm2, orderer3 + peer0.org3 -> vm3 (stop, copy volume, start there)
on $H1 "docker volume ls -q | grep example.com" > "$OUT/volumes_vm1.txt"
move() {  # move <node> <vm> <compose dir relative to test-network> <compose files>
  local n=$1 h=$2 dir=$3 files=$4
  local vol; vol=$(grep -E "(^|_)${n}\$" "$OUT/volumes_vm1.txt" | head -1)
  [ -n "$vol" ] || { log "no volume for $n"; return 1; }
  on $H1 "docker stop $n >/dev/null && docker run --rm --user 0 -v $vol:/v -v /tmp:/b hyperledger/fabric-baseos:3.1.5 tar czf /b/$n.tgz -C /v . && docker rm $n >/dev/null && cat /tmp/$n.tgz" > "$OUT/.tmp_$n.tgz"
  scp -q -F "$C" "$OUT/.tmp_$n.tgz" $h:/tmp/$n.tgz
  on $h "docker volume create $vol >/dev/null && docker run --rm --user 0 -v $vol:/v -v /tmp:/b hyperledger/fabric-baseos:3.1.5 tar xzf /b/$n.tgz -C /v && docker run --rm --user 0 -v $vol:/v hyperledger/fabric-baseos:3.1.5 sh -c 'find /v -type f | wc -l'" > "$OUT/.n_$n" || { log "FAILED: restore $n on $h"; exit 1; }
  local want; want=$(tar tzf "$OUT/.tmp_$n.tgz" | grep -vc '/$'); [ "$(cat "$OUT/.n_$n")" = "$want" ] || { log "FAILED: $n restored $(cat "$OUT/.n_$n") of $want files"; exit 1; }
  rm -f "$OUT/.tmp_$n.tgz" "$OUT/.n_$n"
  on $h "cd $TNR/$dir && DOCKER_SOCK=/var/run/docker.sock docker compose $files up -d --no-deps $n" >> "$OUT/orchestrator.log" 2>&1
  log "moved $n -> $h (volume $vol)"
}
# crypto material was generated on $H1 during bring-up: copy it to vm2 and vm3 first
on $H1 "tar czf - -C fabric3/fabric-samples/test-network organizations" > "$OUT/.tmp_orgs.tgz"
for h in $H2 $H3; do scp -q -F "$C" "$OUT/.tmp_orgs.tgz" $h:/tmp/orgs.tgz; on $h "sudo rm -rf fabric3/fabric-samples/test-network/organizations && tar xzf /tmp/orgs.tgz -C fabric3/fabric-samples/test-network && test -d fabric3/fabric-samples/test-network/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/msp" || { log "FAILED: crypto copy to $h"; exit 1; }; done
rm -f "$OUT/.tmp_orgs.tgz"; log "organizations copied to $H2, $H3"
BFTF="-f compose/compose-bft-test-net.yaml -f compose/docker/docker-compose-bft-test-net.yaml"
ORG3F="-f compose/compose-org3.yaml -f compose/docker/docker-compose-org3.yaml"
move orderer2.example.com $H2 . "$BFTF"; move peer0.org2.example.com $H2 . "$BFTF"
move orderer3.example.com $H3 . "$BFTF"; move peer0.org3.example.com $H3 addOrg3 "$ORG3F"
# --- 3. client traffic from vm1 to moved nodes: forward their published ports
on $H1 "pkill -x socat || true
  fw() { setsid nohup socat TCP-LISTEN:\$1,fork,reuseaddr TCP:\$2:\$1 </dev/null >/dev/null 2>&1 & }
  for p in 9051 9445 7052 7055 9446; do fw \$p $IP2; done; for p in 11051 7056 7057 9447; do fw \$p $IP3; done; sleep 2; echo socat \$(pgrep -c socat)" >> "$OUT/orchestrator.log"
n=$(on $H1 "pgrep -c socat"); [ "$n" = 9 ] || { log "FAILED: $n of 9 port forwards running"; exit 1; }
log "port forwards running"
# --- 4. pinning as E7 on every VM; placement record
for h in $H1 $H2 $H3; do on $h "for c in \$(docker ps --format '{{.Names}}' | grep -E '^peer'); do docker update --cpus 1 --memory 1200m --memory-swap 1200m \$c >/dev/null; done;
  for c in \$(docker ps --format '{{.Names}}' | grep -E '^orderer'); do docker update --cpus 1 --memory $OM --memory-swap $OM \$c >/dev/null; done;
  echo \"\$(hostname) \$(nproc) cpu \$(free -b | awk '/Mem/{print \$2}') B: \$(docker ps --format '{{.Names}}' | grep -E '^(peer|orderer)' | tr '\n' ' ')\""; done > "$OUT/placement.txt"
log "placement $(tr '\n' ';' < "$OUT/placement.txt")"
sleep 20
for pair in "$H2 orderer2.example.com" "$H2 peer0.org2.example.com" "$H3 orderer3.example.com" "$H3 peer0.org3.example.com"; do set -- $pair
  st=$(on $1 "docker inspect -f '{{.State.Running}}' $2 2>/dev/null"); [ "$st" = true ] || { log "FAILED: $2 not running on $1"; on $1 "docker logs --tail 20 $2" >> "$OUT/orchestrator.log" 2>&1; exit 1; }; done
log "moved nodes running"
# --- 5. measure on vm1 (X19 fail phase: the laptop's driver stops and starts vm3c during the round)
# archive an earlier remote run first, so that the X19 driver cannot see its files
on $H1 "[ -d $RDIR ] && mkdir -p XAI-Trust/results/v2/ledger/$XR/aborted && mv $RDIR XAI-Trust/results/v2/ledger/$XR/aborted/${LAY}_${ORD}_\$(date +%s); mkdir -p $RDIR"
[ "$LAY" = C ] && [ "$PHASE" = fail ] && { bash "$HERE/x19/fail_driver.sh" "$OUT" "$RDIR" "$C" & DRIVER=$!; }
on $H1 "[ -d $RDIR ] && mkdir -p XAI-Trust/results/v2/ledger/$XR/aborted && mv $RDIR XAI-Trust/results/v2/ledger/$XR/aborted/${LAY}_${ORD}_\$(date +%s); mkdir -p $RDIR && bash XAI-Trust/src/chain/fabric_v2/azure/$MEAS $ORD \$HOME/$RDIR $PHASE" > "$OUT/measure.out" 2>&1
log "measure rc=$?"
for h in $H2 $H3; do on $h "docker ps -a --format '{{.Names}} {{.Status}}'" > "$OUT/containers_end_$h.txt"; done
[ -n "${DRIVER:-}" ] && wait $DRIVER
rsync -a -e "ssh -F $C" $H1:$RDIR/ "$OUT/"
# --- 6. down everywhere
on $H1 "pkill -x socat; bash XAI-Trust/src/chain/fabric_v2/network/down.sh" >> "$OUT/orchestrator.log" 2>&1
remote_down >> "$OUT/orchestrator.log" 2>&1
log "block done"

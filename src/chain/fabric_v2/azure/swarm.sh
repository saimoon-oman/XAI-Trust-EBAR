#!/usr/bin/env bash
# X13: Docker Swarm across vm1..vm3 (vm1 manager) and the attachable overlay network fabric_test; the test-network
# compose files are switched to use it as an external network (on every VM).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; C=$HERE/ssh_config; on() { local h=$1; shift; ssh -F "$C" "$h" "$@"; }
# usage: swarm.sh [A|B]   (A: vm1 vm2 vm3, B: vm1 vm2b vm3b)
case ${1:-A} in A) W="vm2 vm3" ;; B) W="vm2b vm3b" ;; esac
ADDR=$(on vm1 "hostname -I | awk '{print \$1}'")
for h in vm1 vm2 vm3 vm2b vm3b; do on $h "docker swarm leave -f >/dev/null 2>&1 || true" 2>/dev/null || true; done
on vm1 "docker swarm init --advertise-addr $ADDR >/dev/null"
TOK=$(on vm1 "docker swarm join-token -q worker")
for h in $W; do on $h "docker swarm join --token $TOK $ADDR:2377 >/dev/null && echo \$(hostname) joined"; done
on vm1 "docker network create -d overlay --attachable fabric_test >/dev/null; docker node ls --format '{{.Hostname}} {{.Status}}'"
for h in vm1 $W; do on $h 'cd ~/fabric3/fabric-samples/test-network && for f in compose/compose-bft-test-net.yaml compose/compose-test-net.yaml compose/compose-ca.yaml compose/compose-couch.yaml addOrg3/compose/compose-org3.yaml addOrg3/compose/compose-couch-org3.yaml; do
  grep -q "external: true" $f || sed -i "s/^\(\s*\)name: fabric_test\$/\1name: fabric_test\n\1external: true/" $f; done; grep -c "external: true" compose/compose-bft-test-net.yaml addOrg3/compose/compose-org3.yaml | tr "\n" " "; echo $(hostname)'; done

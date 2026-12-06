#!/usr/bin/env bash
# Always succeeds; removes all Fabric containers, volumes and chaincode images of this network.
FABRIC_HOME="${FABRIC_HOME:-$HOME/fabric3/fabric-samples}"
TN="$FABRIC_HOME/test-network"
export PATH="$FABRIC_HOME/bin:$PATH"
( cd "$TN/addOrg3" 2>/dev/null && ./addOrg3.sh down >/dev/null 2>&1 ) || true
( cd "$TN" 2>/dev/null && ./network.sh down >/dev/null 2>&1 ) || true
ids=$(docker ps -aq --filter "label=service=hyperledger-fabric" 2>/dev/null; docker ps -aq --filter "name=dev-peer" 2>/dev/null; docker ps -aq --filter "name=example.com" 2>/dev/null)
[ -n "$ids" ] && docker rm -f $ids >/dev/null 2>&1 || true
imgs=$(docker images -q --filter "reference=dev-peer*" 2>/dev/null)
[ -n "$imgs" ] && docker rmi -f $imgs >/dev/null 2>&1 || true
rm -f "$(dirname "${BASH_SOURCE[0]}")/.current"
left=$(docker ps -a --format '{{.Names}}' | grep -c -E 'example\.com|dev-peer' || true)
echo "fabric-down: ${left} Fabric containers left"
exit 0

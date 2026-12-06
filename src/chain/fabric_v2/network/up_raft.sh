#!/usr/bin/env bash
# Raft ordering (test-network: 1 Raft orderer), channel ebarchannel, Org1+Org2+Org3, both chaincodes.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$(dirname "${BASH_SOURCE[0]}")/down.sh" >/dev/null 2>&1 || true
cd "$TN"
./network.sh up createChannel -c "$CHANNEL"
(cd addOrg3 && ./addOrg3.sh up -c "$CHANNEL")
"$REPO/src/chain/fabric_v2/network/deploy.sh"
echo "consensus=raft orderers=1" > "$REPO/src/chain/fabric_v2/network/.current"

#!/usr/bin/env bash
# SmartBFT ordering (Fabric 3.x, channel capability V3_0, 4 orderers), Org1+Org2+Org3, both chaincodes.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$(dirname "${BASH_SOURCE[0]}")/down.sh" >/dev/null 2>&1 || true
cd "$TN"
./network.sh up createChannel -bft -c "$CHANNEL"
bash "$REPO/src/chain/fabric_v2/network/wait_channel.sh"
# addOrg3 fetches block 0 as Org3 once, right after submitting the config update; under BFT the update may not be
# committed yet (FORBIDDEN). If so, retry only the join step (the config update already went through).
if ! (cd addOrg3 && ./addOrg3.sh up -c "$CHANNEL"); then
  ok=0
  for i in 1 2 3 4 5 6; do
    sleep 10
    if (cd addOrg3 && bash ../scripts/org3-scripts/joinChannel.sh "$CHANNEL" 3 10 false); then ok=1; echo "org3 joined on retry $i"; break; fi
  done
  [ $ok = 1 ] || { echo "org3 join failed after retries"; exit 1; }
fi
"$REPO/src/chain/fabric_v2/network/deploy.sh"
echo "consensus=bft orderers=4" > "$REPO/src/chain/fabric_v2/network/.current"

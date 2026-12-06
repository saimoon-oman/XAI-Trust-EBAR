#!/usr/bin/env bash
# Raft with 4 orderers (P09): the same 4 orderer containers as the SmartBFT network (compose-bft-test-net.yaml),
# but the channel is created with an etcdraft profile over those 4 consenters, so Raft and SmartBFT differ only in
# consensus. Generated into fabric-samples (not part of the repo): raft4-config/configtx.yaml (bft-config copy with
# the ChannelUsingBFT orderer section replaced by EtcdRaft) and scripts/createChannel_raft4.sh (points at raft4-config).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
"$(dirname "${BASH_SOURCE[0]}")/down.sh" >/dev/null 2>&1 || true
cd "$TN"
mkdir -p raft4-config
python3 - <<'PY'
import re
s = open("bft-config/configtx.yaml").read()
i = s.index("  ChannelUsingBFT:")
j = s.index("      OrdererType: BFT", i)
k = s.index("    Application:", j)
hosts = [("orderer.example.com", 7050), ("orderer2.example.com", 7052), ("orderer3.example.com", 7056), ("orderer4.example.com", 7058)]
base = "../organizations/ordererOrganizations/example.com/orderers"
cons = "".join(f"          - Host: {h}\n            Port: {p}\n            ClientTLSCert: {base}/{h}/tls/server.crt\n"
               f"            ServerTLSCert: {base}/{h}/tls/server.crt\n" for h, p in hosts)
s = s[:j] + "      OrdererType: etcdraft\n      EtcdRaft:\n        Consenters:\n" + cons + s[k:]
open("raft4-config/configtx.yaml", "w").write(s)
PY
sed 's#/bft-config#/raft4-config#' scripts/createChannel.sh > scripts/createChannel_raft4.sh
./network.sh up -bft
FABRIC_CFG_PATH=$PWD/raft4-config bash scripts/createChannel_raft4.sh "$CHANNEL" 3 5 false 1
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
echo "consensus=raft orderers=4" > "$REPO/src/chain/fabric_v2/network/.current"

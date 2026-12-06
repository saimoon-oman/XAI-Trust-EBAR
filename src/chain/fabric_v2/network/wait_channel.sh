#!/usr/bin/env bash
# Wait until the orderer serves the channel config block (BFT/Raft-4 channel creation is asynchronous; addOrg3 fails
# with FORBIDDEN if it asks too early). Polls every 5 s for up to 120 s. Run from the test-network directory.
set +e
source scripts/envVar.sh >/dev/null 2>&1
setGlobals 1 >/dev/null 2>&1
for i in $(seq 1 24); do
  if peer channel fetch config /tmp/ebar_wait_cfg.pb -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com \
       -c "$CHANNEL" --tls --cafile "$ORDERER_CA" >/dev/null 2>&1; then echo "channel $CHANNEL ready after $((i*5)) s"; exit 0; fi
  sleep 5
done
echo "channel $CHANNEL not ready after 120 s"; exit 1

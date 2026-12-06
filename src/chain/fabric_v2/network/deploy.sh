#!/usr/bin/env bash
# Deploy the EBAR chaincode (all 3 orgs install + approve) and the CSDE v1 chaincode (xaitrust-v1).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$TN"
./network.sh deployCC -c "$CHANNEL" -ccn ebar -ccp "$EBAR_CC" -ccl javascript -ccep "$EBAR_POLICY"
# Org3 must also install and approve so its peer can endorse (commit only needed the 2-of-3 majority).
(
  set +euo pipefail  # test-network helpers rely on non-zero grep results
  source scripts/utils.sh
  . scripts/envVar.sh
  . scripts/ccutils.sh
  CHANNEL_NAME="$CHANNEL"; CC_NAME=ebar; CC_VERSION=1.0; CC_SEQUENCE=1; INIT_REQUIRED=""; CC_COLL_CONFIG=""
  CC_END_POLICY="--signature-policy $EBAR_POLICY"
  PACKAGE_ID=$(peer lifecycle chaincode calculatepackageid ebar.tar.gz)
  installChaincode 3
  approveForMyOrg 3
)
./network.sh deployCC -c "$CHANNEL" -ccn xaitrust-v1 -ccp "$V1_CC" -ccl javascript
peer lifecycle chaincode querycommitted -C "$CHANNEL" -n ebar --output json 2>/dev/null | head -40 || true

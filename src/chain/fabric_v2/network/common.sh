#!/usr/bin/env bash
# Shared settings for the Fabric 3.1 "single-host Docker emulation of a three-organisation network" (P05.2).
set -euo pipefail
export FABRIC_HOME="${FABRIC_HOME:-$HOME/fabric3/fabric-samples}"
export TN="$FABRIC_HOME/test-network"
export PATH="$FABRIC_HOME/bin:$PATH"
export FABRIC_CFG_PATH="$FABRIC_HOME/config"
export CHANNEL="${CHANNEL:-ebarchannel}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
export REPO
export EBAR_CC="$REPO/src/chain/fabric_v2/chaincode-ebar"
export V1_CC="$REPO/src/chain/fabric_caliper/chaincode-javascript"
# One chaincode-level policy for all EBAR functions (creator checks are inside the chaincode).
export EBAR_POLICY="${EBAR_POLICY:-OutOf(2,'Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')}"
[ -x "$FABRIC_HOME/bin/peer" ] || { echo "Fabric binaries not found under $FABRIC_HOME (run P05.1)"; exit 1; }

#!/usr/bin/env bash
# X13 layout B (docs/preregistration.md "X13"): org2's and org3's nodes move to two more regions.
#   vm1 (eastasia, layout A VM, 10.10.1.11) keeps orderer1, peer0.org1, the client and Caliper
#   vm2b (indiasouthcentral, Standard_B2as_v2, 10.30.1.12)  orderer2, peer0.org2
#   vm3b (indiasouthcentral, Standard_B2as_v2, 10.30.1.13)  orderer3, peer0.org3
# (uaenorth was planned for vm2b but no longer offers these sizes to the subscription: preregistration Deviations.)
# The VNets are peered (global VNet peering), so the swarm and Fabric use private addresses. The new VMs get a public IP
# for outbound package and image downloads only; their NSG admits nothing from the internet (default rules allow
# VirtualNetwork traffic, which includes the peered VNets). Auto-shutdown 16:00 UTC, as for layout A.
set -euo pipefail
AZ=${AZ:-$HOME/.azcli/bin/az}
RG=xai-trust-ledger
KEY=$HOME/.ssh/xai_azure.pub
IMG=Canonical:ubuntu-24_04-lts:server:latest

mk_region() {   # name location prefix
  local n=$1 loc=$2 pre=$3
  $AZ network nsg create -g $RG -n nsg-$n -l $loc -o none
  $AZ network vnet create -g $RG -n vnet-$n -l $loc --address-prefixes $pre.0.0/16 --subnet-name default \
      --subnet-prefixes $pre.1.0/24 --network-security-group nsg-$n -o none
}
peer() {        # vnetA vnetB
  $AZ network vnet peering create -g $RG -n $1-to-$2 --vnet-name vnet-$1 --remote-vnet vnet-$2 --allow-vnet-access -o none
  $AZ network vnet peering create -g $RG -n $2-to-$1 --vnet-name vnet-$2 --remote-vnet vnet-$1 --allow-vnet-access -o none
}
mk_vm() {       # name location region size ip
  $AZ vm create -g $RG -n $1 -l $2 --image $IMG --size $4 --admin-username azureuser --ssh-key-values $KEY \
      --vnet-name vnet-$3 --subnet default --private-ip-address $5 --nsg "" --public-ip-sku Standard \
      --os-disk-size-gb 64 --security-type Standard -o none
  $AZ vm auto-shutdown -g $RG -n $1 --time 1600 --location $2 -o none || echo "no auto-shutdown in $2: delete the VM by hand after the block"
}

# mk_region b3 indiasouthcentral 10.30 && peer a b3     (done on the first run)
$AZ network vnet show -g $RG -n vnet-b3 -o none 2>/dev/null || { mk_region b3 indiasouthcentral 10.30; peer a b3; }
mk_vm vm2b indiasouthcentral b3 Standard_B2as_v2 10.30.1.12
mk_vm vm3b indiasouthcentral b3 Standard_B2as_v2 10.30.1.13
$AZ vm list -g $RG -d --query "[].{n:name,l:location,size:hardwareProfile.vmSize,ip:privateIps,s:powerState}" -o table

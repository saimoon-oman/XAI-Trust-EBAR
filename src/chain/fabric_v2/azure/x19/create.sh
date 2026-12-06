#!/usr/bin/env bash
# X19 (docs/preregistration.md "X15-X19"): three regions, 4-vCPU VMs, one per organisation.
#   vm1c eastasia          Standard_B4as_v2 (x86)   10.50.1.11  Org1 peer, orderers 1+4, Caliper, X5 client; SSH entry
#   vm2c indiasouthcentral Standard_B4as_v2 (x86)   10.60.1.12  Org2 peer, orderer 2
#   vm3c japaneast         Standard_B4ps_v2 (ARM64) 10.70.1.13  Org3 peer, orderer 3 (the only size offered there)
# VNets peered pairwise (global peering). SSH from the internet only to vm1c, only from the laptop's address.
# vm2c/vm3c get a public IP for outbound downloads only (their NSG admits nothing from the internet).
set -euo pipefail
AZ=${AZ:-$HOME/.azcli/bin/az}; RG=xai-trust-x19; KEY=$HOME/.ssh/xai_azure.pub; MYIP=${MYIP:?laptop public IP}
X86=Canonical:ubuntu-24_04-lts:server:latest; ARM=Canonical:ubuntu-24_04-lts:server-arm64:latest
$AZ group create -n $RG -l eastasia -o none
net() { $AZ network nsg create -g $RG -n nsg-$1 -l $2 -o none
        $AZ network vnet create -g $RG -n vnet-$1 -l $2 --address-prefixes $3.0.0/16 --subnet-name default \
            --subnet-prefixes $3.1.0/24 --network-security-group nsg-$1 -o none; }
net c1 eastasia 10.50; net c2 indiasouthcentral 10.60; net c3 japaneast 10.70
$AZ network nsg rule create -g $RG --nsg-name nsg-c1 -n ssh-laptop --priority 100 --source-address-prefixes ${MYNET:-$MYIP/32} \
    --destination-port-ranges 22 --protocol Tcp --access Allow -o none
for p in "c1 c2" "c1 c3" "c2 c3"; do set -- $p
  $AZ network vnet peering create -g $RG -n $1-$2 --vnet-name vnet-$1 --remote-vnet vnet-$2 --allow-vnet-access -o none
  $AZ network vnet peering create -g $RG -n $2-$1 --vnet-name vnet-$2 --remote-vnet vnet-$1 --allow-vnet-access -o none; done
vm() { $AZ vm create -g $RG -n $1 -l $2 --image $3 --size $4 --admin-username azureuser --ssh-key-values $KEY \
         --vnet-name vnet-$5 --subnet default --private-ip-address $6 --nsg "" --public-ip-sku Standard \
         --os-disk-size-gb 64 --security-type Standard -o none; }
vm vm1c eastasia $X86 Standard_B4as_v2 c1 10.50.1.11 &
vm vm2c indiasouthcentral $X86 Standard_B4as_v2 c2 10.60.1.12 &
vm vm3c japaneast $ARM Standard_B4ps_v2 c3 10.70.1.13 &
wait
$AZ vm list -g $RG -d --query "[].{n:name,l:location,size:hardwareProfile.vmSize,ip:privateIps,pub:publicIps,s:powerState}" -o table

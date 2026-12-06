#!/usr/bin/env bash
# X19 setup from the laptop, after create.sh: ssh_config, provision (Docker + pinned Fabric images by multi-arch
# digest), copy fabric-samples to all VMs, copy the repo (code, D2 data, Caliper node_modules) to vm1c, Node 22 and the
# locked Python venv on vm1c, Docker Swarm overlay across the three VMs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../../../.." && pwd)"
AZ=${AZ:-$HOME/.azcli/bin/az}; RG=xai-trust-x19; C=$HERE/ssh_config
PUB=$($AZ vm show -d -g $RG -n vm1c --query publicIps -o tsv)
python3 - "$C" "$PUB" <<'PY'
import re, sys
p, ip = sys.argv[1], sys.argv[2]; s = open(p).read()
s = re.sub(r"(Host vm1c\n  HostName )\S+", r"\g<1>" + ip, s); open(p, "w").write(s)
PY
on() { local h=$1; shift; ssh -F "$C" "$h" "$@"; }
for h in vm1c vm2c vm3c; do on $h "uname -m; nproc; free -g | awk '/Mem/{print \$2\" GiB\"}'" | tr '\n' ' '; echo " $h"; done
for h in vm1c vm2c vm3c; do on $h 'bash -s' < "$HERE/../provision.sh" > /tmp/x19_prov_$h.log 2>&1 & done; wait
for h in vm1c vm2c vm3c; do tail -1 /tmp/x19_prov_$h.log; done
for h in vm1c vm2c vm3c; do rsync -a --delete -e "ssh -F $C" $HOME/fabric3/ $h:fabric3/ & done; wait
rsync -a -e "ssh -F $C" --exclude .venv --exclude .git --exclude 'results/' --exclude 'data/raw' --exclude 'kaggle/' \
  --exclude 'paper/' --include 'data/processed/px4sih/***' --exclude 'data/processed/*' "$REPO/" vm1c:XAI-Trust/
# the registry setup reads the E2 registry and CAS (results/ is excluded above)
(cd "$REPO" && rsync -a -e "ssh -F $HERE/ssh_config" --relative results/v2/raw/e2_rap vm1c:XAI-Trust/)
on vm1c 'mkdir -p XAI-Trust/results/v2/ledger XAI-Trust/results/v2/raw && cd /tmp && curl -fsSL https://nodejs.org/dist/v22.23.5/node-v22.23.5-linux-x64.tar.xz | sudo tar xJ -C /usr/local --strip-components=1 && node --version'
on vm1c 'curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; cd XAI-Trust && ~/.local/bin/uv venv -q --python 3.12 .venv && ~/.local/bin/uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt && .venv/bin/python -c "import numpy, pandas; print(\"venv ok\")"'
ADDR=$(on vm1c "hostname -I | awk '{print \$1}'")
for h in vm1c vm2c vm3c; do on $h "docker swarm leave -f >/dev/null 2>&1 || true"; done
on vm1c "docker swarm init --advertise-addr $ADDR >/dev/null"; TOK=$(on vm1c "docker swarm join-token -q worker")
for h in vm2c vm3c; do on $h "docker swarm join --token $TOK $ADDR:2377 >/dev/null && echo \$(hostname) joined"; done
on vm1c "docker network create -d overlay --attachable fabric_test >/dev/null; docker node ls --format '{{.Hostname}} {{.Status}}'"
for h in vm1c vm2c vm3c; do on $h 'cd ~/fabric3/fabric-samples/test-network && for f in compose/compose-bft-test-net.yaml compose/compose-test-net.yaml compose/compose-ca.yaml compose/compose-couch.yaml addOrg3/compose/compose-org3.yaml addOrg3/compose/compose-couch-org3.yaml; do
  grep -q "external: true" $f || sed -i "s/^\(\s*\)name: fabric_test\$/\1name: fabric_test\n\1external: true/" $f; done; echo $(hostname) compose patched'; done
echo "setup done"

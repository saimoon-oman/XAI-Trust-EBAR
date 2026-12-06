#!/usr/bin/env bash
# X13: run ON each VM (as azureuser). Docker, compose, socat; the Fabric images pinned by digest (network/VERSIONS).
set -euo pipefail
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io docker-compose-v2 socat jq rsync iputils-ping > /dev/null
sudo usermod -aG docker "$USER"
# Exact digests of the laptop images (network/VERSIONS). Docker Hub's 3.1.5 tags now resolve to other digests, so the
# Fabric images come from ghcr.io by digest; nodeenv 2.5 is only on Docker Hub (same digest as the laptop).
pull() { sudo docker pull -q "$2" > /dev/null && sudo docker tag "$2" "$1"; }
G=ghcr.io/hyperledger
pull hyperledger/fabric-peer:3.1.5 $G/fabric-peer@sha256:db65e6f6698e251c92041935598f539cbab35d7624e433c9637c073e68cdd2e3
pull hyperledger/fabric-orderer:3.1.5 $G/fabric-orderer@sha256:9d15017ba215b186a1401079e9aa68723e2d993fd366c4f2b0c8381b008fe2f7
pull hyperledger/fabric-ccenv:3.1.5 $G/fabric-ccenv@sha256:274c7d10872ddbf161ad7b08c06eb3eafbfe336531a606f5af7a90a5d2f6af88
pull hyperledger/fabric-baseos:3.1.5 $G/fabric-baseos@sha256:9673173d2bbf7aac4ba9257f3bb9534ae07bcbc461a9bf047af7e51fb902e100
pull hyperledger/fabric-nodeenv:2.5 hyperledger/fabric-nodeenv@sha256:17e2d447ca0de5b4e3f6950a1c9b24ecfdeecdd90e111e11d771970d35159bf1
for t in peer orderer ccenv baseos; do sudo docker tag hyperledger/fabric-$t:3.1.5 hyperledger/fabric-$t:latest; done
sudo docker tag hyperledger/fabric-nodeenv:2.5 hyperledger/fabric-nodeenv:latest
for t in fabric-peer:3.1.5 fabric-orderer:3.1.5 fabric-ccenv:3.1.5 fabric-baseos:3.1.5 fabric-nodeenv:2.5; do echo "digest $t $(sudo docker inspect --format '{{json .RepoDigests}}' hyperledger/$t)"; done
echo "provisioned $(hostname) docker $(sudo docker version --format '{{.Server.Version}}')"

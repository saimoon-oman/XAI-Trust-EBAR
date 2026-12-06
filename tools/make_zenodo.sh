#!/usr/bin/env bash
# P13.3: assemble the Zenodo upload folder dist/zenodo/ from git tag submission-v1 (the user creates the Zenodo record).
# Contents: source tarball at the tag (code, configs, Dockerfile + lock, Caliper/network configs, docs, pre-registration),
# results/v2 (raw results, tables, figures, ledger logs), processed D2 windows (ours, CC BY 4.0), and checksums.
# Not included: raw third-party data, and processed D1 (IEEE DataPort terms) and D9 (non-commercial licence) data;
# ARTIFACT.md and data/DATASHEET.md tell users where to obtain them.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-submission-v1}"
OUT="$REPO/dist/zenodo"
mkdir -p "$OUT"
cd "$REPO"
git rev-parse -q --verify "refs/tags/$TAG" > /dev/null || { echo "tag $TAG not found"; exit 1; }
git archive --format=tar.gz --prefix="xai-trust-$TAG/" -o "$OUT/xai-trust-$TAG-source.tar.gz" "$TAG" -- . \
  ":(exclude)data/processed/rflymad" ":(exclude)data/processed/uav_attack"   # D9 non-commercial; D1 DataPort terms: regenerate with the adapters
git archive --format=tar.gz --prefix="xai-trust-$TAG/" -o "$OUT/xai-trust-$TAG-results-v2.tar.gz" "$TAG" results/v2
tar -czf "$OUT/xai-trust-D2-px4sih-processed.tar.gz" -C "$REPO/data/processed" px4sih
cp "$REPO/ARTIFACT.md" "$OUT/README.md"
( cd "$OUT" && sha256sum ./*.tar.gz README.md > SHA256SUMS )
ls -la "$OUT"

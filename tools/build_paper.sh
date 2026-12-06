#!/usr/bin/env bash
# P12.6: build paper/journal/main.pdf. Figures and numbers come from results/v2 (never edited by hand);
# LaTeX runs inside the official texlive/texlive Docker image, so no system TeX installation is needed.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venv/bin/python"
mkdir -p "$REPO/paper/journal/figures"
cp "$REPO"/results/v2/figures/fig_*.pdf "$REPO/paper/journal/figures/"
PYTHONPATH="$REPO/src" "$PY" "$REPO/tools/export_numbers.py"
"$PY" "$REPO/tools/check_numbers.py"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO/paper/journal:/w" -w /w texlive/texlive:latest \
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

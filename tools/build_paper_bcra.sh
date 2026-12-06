#!/usr/bin/env bash
# Build paper/bcra/main.pdf (BCRA submission draft, Elsevier cas-sc). Figures and numbers come from results/v2
# (never edited by hand). LaTeX runs inside the official texlive/texlive Docker image.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venv/bin/python"
OUT="$REPO/paper/bcra"
mkdir -p "$OUT/figures" "$OUT/generated"
cp "$REPO"/results/v2/figures/fig_*.pdf "$OUT/figures/"
PYTHONPATH="$REPO/src" "$PY" "$REPO/tools/export_numbers.py"
cp "$REPO"/paper/journal/generated/*.tex "$OUT/generated/"
"$PY" "$REPO/tools/check_numbers.py" "$OUT"/main.tex "$OUT"/sections/{results,discussion,conclusion,appendix,appendix_privacy,appendix_fl,system,security}.tex
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$OUT:/w" -w /w texlive/texlive:latest \
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

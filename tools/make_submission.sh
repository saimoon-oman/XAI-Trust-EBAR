#!/usr/bin/env bash
# P13.6: assemble paper/journal/submission/ for the authors to upload (Claude Code never submits).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
J="$REPO/paper/journal"
OUT="$J/submission"
mkdir -p "$OUT/figures"
cp "$J/main.pdf" "$OUT/manuscript.pdf"
cp "$J/highlights.txt" "$OUT/highlights.txt"
cp "$J/cover_letter.md" "$OUT/cover_letter.md"
cp "$J/declarations.md" "$OUT/declarations.md"
cp "$J/response_to_csde_reviewers.md" "$OUT/supplementary_response_to_conference_reviewers.md"
cp "$J"/figures/fig_*.pdf "$OUT/figures/"
cp "$REPO"/results/v2/figures/fig_*.png "$OUT/figures/"
( cd "$J" && python3 -I -c "
import zipfile, glob
fs=['main.tex','refs.bib','highlights.txt','main.bbl']+sorted(glob.glob('sections/*.tex'))+sorted(glob.glob('figures/*.pdf'))+['generated/numbers.tex']
with zipfile.ZipFile('submission/latex_source.zip','w',zipfile.ZIP_DEFLATED) as z:
    [z.write(f) for f in fs]
print(len(fs),'files in latex_source.zip')" )
( cd "$OUT" && sha256sum manuscript.pdf latex_source.zip > SHA256SUMS )
ls -la "$OUT"

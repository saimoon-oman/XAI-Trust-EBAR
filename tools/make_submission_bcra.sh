#!/usr/bin/env bash
# Assemble paper/bcra/submission/ for the author to upload (Claude Code never submits).
# manuscript.pdf, highlights.txt, cover_letter.md, graphical_abstract.pdf, latex_source.zip (compiles standalone), SHA256SUMS
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="$REPO/paper/bcra"; OUT="$B/submission"
"$REPO/.venv/bin/python" "$REPO/tools/graphical_abstract.py" >/dev/null
mkdir -p "$OUT"
cp "$B/main.pdf" "$OUT/manuscript.pdf"
cp "$B/highlights.txt" "$B/cover_letter.md" "$B/graphical_abstract.pdf" "$OUT/"
( cd "$B" && rm -f submission/latex_source.zip && python3 -I -c "
import zipfile, glob
fs=['main.tex','main.bbl','refs.bib']+sorted(glob.glob('sections/*.tex'))+sorted(glob.glob('generated/*.tex'))+sorted(glob.glob('figures/*.pdf'))
with zipfile.ZipFile('submission/latex_source.zip','w',zipfile.ZIP_DEFLATED) as z:
    [z.write(f) for f in fs]
print(len(fs),'files in latex_source.zip')" )
( cd "$OUT" && sha256sum manuscript.pdf highlights.txt cover_letter.md graphical_abstract.pdf latex_source.zip differences_from_conference.docx differences_from_conference.md > SHA256SUMS )
echo "submission package: $OUT"

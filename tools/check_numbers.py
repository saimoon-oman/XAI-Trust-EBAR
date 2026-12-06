"""P11.4: fail if a results/discussion section or the abstract contains a bare numeral with a decimal point or a
percent sign; such numbers must come from paper/journal/generated/numbers.tex macros.

    python tools/check_numbers.py [files...]   (default: sections/{results,discussion,abstract}.tex if present)

Ignored: LaTeX comments, \\label/\\ref/\\cite/\\eqref/\\SI-free arguments of \\includegraphics/\\input, and tokens
listed in tools/numbers_allowlist.txt (one exact token per line, e.g. equation constants such as 0.5 for the threshold).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "paper" / "journal" / "sections"
ALLOW = ROOT / "tools" / "numbers_allowlist.txt"
NUM = re.compile(r"(?<![A-Za-z\\{_^])(\d+\.\d+|\d+(?:\.\d+)?(?:\s|\\,|~)*\\%|\d+(?:\.\d+)?\s*%)")
SKIP_ARGS = re.compile(r"\\(label|ref|eqref|cref|Cref|cite|citep|citet|includegraphics(\[[^\]]*\])?|input|include|url|href)\{[^}]*\}")


def strip(tex: str) -> str:
    tex = re.sub(r"(?<!\\)%.*", "", tex)          # comments (an escaped \% is kept)
    return SKIP_ARGS.sub("", tex)


def check(paths: list[Path]) -> list[str]:
    allow = set(ALLOW.read_text().split()) if ALLOW.exists() else set()
    bad = []
    for p in paths:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for m in NUM.finditer(strip(line)):
                tok = m.group(1).replace(" ", "").replace("\\,", "").replace("~", "")
                if tok not in allow:
                    bad.append(f"{p.relative_to(ROOT)}:{i}: bare number '{tok}'")
    return bad


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    paths = [Path(a).resolve() for a in argv] or [SEC / f"{n}.tex" for n in ("results", "discussion", "abstract")
                                                 if (SEC / f"{n}.tex").exists()]
    bad = check(paths)
    print("\n".join(bad) if bad else f"check_numbers: OK ({len(paths)} file(s))")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

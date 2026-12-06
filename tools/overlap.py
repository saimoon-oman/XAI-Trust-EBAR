"""P13.4 similarity hygiene: word n-gram overlap between the journal manuscript and the CSDE camera-ready text.

    python tools/overlap.py [--n 8] [--min-span 12]

Both texts are taken from their LaTeX sources (no PDF text extraction is available on this machine): comments,
commands, math, citations, labels and table/figure environments are stripped, words are lower-cased.
Reports (i) the share of the journal's word n-grams that also occur in the CSDE text and (ii) every maximal shared span
of at least --min-span words, longest first. Writes paper/journal/overlap_report.md.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "paper" / "journal"
CSDE = ROOT / "paper" / "main_v3_CAMERA.tex"


def strip(tex: str) -> list[str]:
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\begin\{(table|figure|tabular|tabularx|algorithm|equation|align)\*?\}.*?\\end\{\1\*?\}", " ", tex, flags=re.S)
    tex = re.sub(r"\$[^$]*\$|\\\[.*?\\\]", " ", tex, flags=re.S)
    tex = re.sub(r"\\(cite\w*|ref|cref|Cref|label|eqref|url|includegraphics|input|bibliography\w*)\*?(\[[^\]]*\])?\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\[A-Za-z]+\*?", " ", tex)          # remaining commands (incl. number macros) -> gap
    tex = re.sub(r"[{}~]", " ", tex)
    return re.findall(r"[a-z0-9][a-z0-9'\-]*", tex.lower())


def journal_text() -> str:
    main = (J / "main.tex").read_text()
    parts = [main] + [(J / "sections" / f"{n}.tex").read_text() for n in
                      ("abstract", "intro", "related", "system", "security", "workload", "setup", "results", "discussion",
                       "conclusion", "appendix") if (J / "sections" / f"{n}.tex").exists()]
    return "\n".join(parts)


def spans(a: list[str], bset: set, n: int) -> list[tuple[int, int]]:
    hit = [tuple(a[i:i + n]) in bset for i in range(len(a) - n + 1)]
    out, i = [], 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j + 1 < len(hit) and hit[j + 1]:
                j += 1
            out.append((i, j + n))          # word span [i, j+n)
            i = j + 1
        else:
            i += 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--min-span", type=int, default=12)
    ap.add_argument("--dir", default="paper/journal", help="manuscript folder (main.tex + sections/), relative to the repo")
    a = ap.parse_args(argv)
    global J
    J = ROOT / a.dir
    jw, cw = strip(journal_text()), strip(CSDE.read_text())
    cset = {tuple(cw[i:i + a.n]) for i in range(len(cw) - a.n + 1)}
    total = max(1, len(jw) - a.n + 1)
    shared = sum(tuple(jw[i:i + a.n]) in cset for i in range(total))
    sp = sorted(spans(jw, cset, a.n), key=lambda s: s[0] - s[1])
    long = [s for s in sp if s[1] - s[0] >= a.min_span]
    covered = len({k for s, e in sp for k in range(s, e)})
    lines = [f"# Overlap report (P13.4)\n",
             f"Journal words: {len(jw):,}; CSDE words: {len(cw):,}; n = {a.n}.",
             f"- Share of journal {a.n}-grams also in the CSDE text: **{100 * shared / total:.1f} %**",
             f"- Share of journal words inside a shared span of >= {a.n} words: **{100 * covered / max(1, len(jw)):.1f} %**",
             f"- Shared spans of >= {a.min_span} words: **{len(long)}**\n"]
    for s, e in long[:40]:
        lines.append(f"- ({e - s} words) \"{' '.join(jw[s:e])}\"")
    lines.append("\nLongest shared spans overall (any length >= n):")
    for s, e in sp[:10]:
        lines.append(f"- ({e - s} words) \"{' '.join(jw[s:e])}\"")
    (J / "overlap_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:5]))
    return 1 if long else 0


if __name__ == "__main__":
    raise SystemExit(main())

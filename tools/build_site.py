"""Build website/index.html from website/src/index.html.

{{Macro}}  -> the value of \\Macro in paper/journal/generated/numbers.tex, formatted for text (1{,}000 -> 1,000).
{{#Macro}} -> the same value as a bare JS number (1{,}000 -> 1000), for chart data.
Unknown macros are an error, so the site cannot show a number that the paper does not have.
Figures listed in FIGS are copied from results/v2/figures to website/assets/fig.
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = ROOT / "paper/journal/generated/numbers.tex"
SRC = ROOT / "website/src/index.html"
OUT = ROOT / "website/index.html"
FIGS = ["fig_architecture.png", "fig_rap_sequence.png", "fig_e1_shopping.png", "fig_e3_detection.png",
        "fig_e4_robustness.png", "fig_e7_latency.png", "fig_e7_storage.png", "fig_x5_cost.png", "fig_e8_recovery.png"]


def load():
    nums = {}
    for line in NUM.read_text().splitlines():
        m = re.match(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}%", line)
        if m:
            nums[m.group(1)] = m.group(2)
    return nums


def main() -> int:
    nums = load()
    missing = set()

    def text(m):
        k = m.group(2)
        if k not in nums:
            missing.add(k)
            return "?"
        v = nums[k]
        if m.group(1):
            v = v.replace("{,}", "")
            float(v)  # must be numeric
            return v
        return v.replace("{,}", ",").replace("--", "–")

    html = re.sub(r"\{\{(#?)([A-Za-z]+)\}\}", text, SRC.read_text())
    if missing:
        print("unknown macros:", sorted(missing), file=sys.stderr)
        return 1
    OUT.write_text(html)
    for f in FIGS:
        shutil.copy2(ROOT / "results/v2/figures" / f, ROOT / "website/assets/fig" / f)
    print(f"wrote {OUT} ({len(html)} bytes), {len(FIGS)} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

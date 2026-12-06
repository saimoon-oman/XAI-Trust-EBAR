"""P11.4: numbers export and bare-number check."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_numbers  # noqa: E402
import export_numbers as en  # noqa: E402


def test_macro_names_have_no_digits():
    assert en.macro("Efour", "Scale", "F4") == "EfourScaleFFour"
    assert not re.search(r"\d", en.macro("x", 100, "p99"))


def test_formatting_rules():
    assert en.fmt(0.34412, "f1") == "0.344" and en.fmt(0.991, "pct") == "99.1"
    assert en.fmt(2137.3, "ms") == "2{,}137" and en.fmt(1.1e-5, "p").startswith("1.1\\times10^{-")


def test_export_is_complete_and_unique():
    n = en.build()
    assert len(n.rows) > 300 and all(not re.search(r"\d", k) for k in n.rows)


def test_check_numbers_stub_passes_and_bad_stub_fails():
    fx = ROOT / "tests" / "fixtures"
    assert check_numbers.check([fx / "results_stub_ok.tex"]) == []
    assert len(check_numbers.check([fx / "results_stub_bad.tex"])) == 2

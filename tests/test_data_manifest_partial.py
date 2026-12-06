"""--verify --present-only: a public checkout without the non-redistributable datasets verifies what it has."""
from pathlib import Path

import tools.data_manifest as dm


def _setup(tmp_path: Path, monkeypatch):
    root = tmp_path
    (root / "data" / "processed" / "a").mkdir(parents=True)
    (root / "data" / "processed" / "b").mkdir(parents=True)
    fa = root / "data" / "processed" / "a" / "x.csv"
    fb = root / "data" / "processed" / "b" / "y.csv"
    fa.write_text("1\n")
    fb.write_text("2\n")
    monkeypatch.setattr(dm, "ROOT", root)
    monkeypatch.setattr(dm, "MANIFEST", root / "data" / "MANIFEST.sha256")
    monkeypatch.setattr(dm, "ROOTS", ("data/processed",))
    assert dm.write() == 0
    return fa, fb


def test_full_verify_fails_when_a_dataset_is_absent(tmp_path, monkeypatch):
    _, fb = _setup(tmp_path, monkeypatch)
    fb.unlink()
    assert dm.verify() == 1


def test_present_only_passes_when_a_dataset_is_absent(tmp_path, monkeypatch, capsys):
    _, fb = _setup(tmp_path, monkeypatch)
    fb.unlink()
    assert dm.verify(present_only=True) == 0
    assert "not present 1" in capsys.readouterr().out


def test_present_only_still_fails_on_a_changed_file(tmp_path, monkeypatch):
    fa, fb = _setup(tmp_path, monkeypatch)
    fb.unlink()
    fa.write_text("tampered\n")
    assert dm.verify(present_only=True) == 1


def test_present_only_still_fails_on_an_extra_file(tmp_path, monkeypatch):
    fa, _ = _setup(tmp_path, monkeypatch)
    (fa.parent / "new.csv").write_text("3\n")
    assert dm.verify(present_only=True) == 1

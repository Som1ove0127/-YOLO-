"""Release checks using tiny isolated inputs rather than the installed copy."""
import hashlib
from pathlib import Path
import runpy
import sys
import zipfile

import pytest


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    code = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_release.py"))
    paths = ("StoveGuard/runtime/python.exe", "StoveGuard/runtime/Qt/bin/core.dll",
             "Setup.exe", "StoveGuard/desktop.pyw", "payload.txt")
    sums = {}
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(name.encode())
        sums[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "release.json").write_text("{}", encoding="utf-8")
    return code, sums


def test_runtime_requires_complete_manifest_and_matching_bytes(tmp_path, release):
    code, sums = release
    check = code["verify_files"]
    check(tmp_path, sums, set(sums))
    name = "StoveGuard/runtime/Qt/bin/core.dll"
    with pytest.raises(ValueError, match="Incomplete"):
        check(tmp_path, sums, set(sums) - {name})
    (tmp_path / name).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="core.dll"):
        check(tmp_path, sums, set(sums))


def test_offline_archive_includes_only_manifest_and_checks_contents(tmp_path, release):
    code, sums = release
    archive = code["archive_release"]
    (tmp_path / "StoveGuard/private.db").write_bytes(b"local")
    (tmp_path / "StoveGuard/unlisted.mp4").write_bytes(b"local")
    dest = tmp_path / "out" / "package.zip"
    archive(tmp_path, dest, sums)
    with zipfile.ZipFile(dest) as package:
        assert set(package.namelist()) == set(sums) | {"release.json"}
        assert package.testzip() is None
    with pytest.raises(ValueError, match="new archive"):
        archive(tmp_path, dest, sums)
    (tmp_path / "Setup.exe").write_bytes(b"wrong")
    wrong = tmp_path / "wrong.zip"
    with pytest.raises(ValueError, match="Setup.exe"):
        archive(tmp_path, wrong, sums)
    assert not wrong.exists()

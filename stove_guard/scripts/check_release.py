"""Verify a local offline build, optionally against the Python wheel. No network or user DB."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stove_guard import __version__
from stove_guard.profiles import FUSIONS, POT


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(folder, wheel=None):
    app = folder / "StoveGuard"
    release = json.loads((folder / "release.json").read_bytes())
    require(release["version"] == __version__, "Version mismatch")
    files = (folder / "payload.txt").read_text(encoding="utf8").splitlines()
    items = {Path(name).as_posix() for name in files}
    require(len(items) == len(files) == release["payload_files"], "Invalid manifest count")
    for name in items:
        path = Path(name)
        require(not path.anchor and ".." not in path.parts and (app / path).is_file(), name)
        require(path.suffix.lower() not in {".db", ".sqlite", ".sqlite3", ".log", ".pyc"}
                and path.name not in {".env", "workspace.txt", "direct_url.json"}, name)
        if path.suffix.lower() in {".mp4", ".webm", ".avi", ".mov", ".mkv"}:
            require(name in {"src/stove_guard/web/static/kitchen-loop." + ext for ext in ("mp4", "webm")}, name)
    required = {"StoveGuard.exe", "desktop.pyw", "client_status.py", "client_ui.py",
                "runtime/pythonw.exe", "runtime/python.exe", "models/pretrained/yolo11n.pt",
                POT["r15"], *FUSIONS["quad_p"], *FUSIONS["em_tta"]}
    require(required <= items, f"Missing {required-items}")
    sums = release["application_sha256"]
    expected = {"Setup.exe", "payload.txt"} | {"StoveGuard/" + n for n in items if not n.startswith("runtime/")}
    require(set(sums) == expected, "Incomplete application checksums")
    for name, digest in sums.items():
        with (folder / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, name)
    evidence = app / "docs/evidence/flame_trials"
    quad = json.loads((evidence / "views/quad_p_dev.json").read_bytes())
    em = json.loads((evidence / "eipm_frozen/holdout_results.json").read_bytes())
    hashes = [quad[k] for k in ("sha256", "secondary_sha256", "third_sha256", "fourth_sha256")]
    hashes.extend(em["protocol"]["weights"][key]["sha256"] for key in ("E", "M"))
    for name, digest in zip((*FUSIONS["quad_p"], *FUSIONS["em_tta"]), hashes, strict=True):
        require(sums["StoveGuard/" + name] == digest, f"Unexpected checkpoint {name}")
    if wheel:
        with zipfile.ZipFile(wheel) as package:
            require(package.testzip() is None, "Damaged wheel")
            require(f"stove_guard-{__version__}.dist-info/METADATA" in package.namelist(), "Wrong wheel version")
            for name in items:
                if name.startswith("src/stove_guard/"):
                    require(package.read(name[4:]) == (app / name).read_bytes(), name)
    print(f"PASS {__version__} | payload {len(items)} | SHA-256 {len(sums)} | fusion weights 6 | wheel {bool(wheel)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "build/windows")
    parser.add_argument("--wheel", type=Path)
    options = parser.parse_args()
    check(options.folder, options.wheel)

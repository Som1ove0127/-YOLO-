"""Verify a local offline build, optionally against the Python wheel. No network or user DB."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stove_guard import __version__
from stove_guard.profiles import FUSIONS, POT


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files(folder, sums, paths):
    require(set(sums) == paths, "Incomplete file checksums")
    for name, digest in sums.items():
        with (folder / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, name)


def archive_release(folder, destination, sums):
    """Distribute only verified payload items. Never zip the whole working directory."""
    require(not destination.exists(), "Choose a new archive path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = {**sums, "release.json": hashlib.sha256((folder / "release.json").read_bytes()).hexdigest()}
    size = sum((folder / name).stat().st_size for name in files)
    require(shutil.disk_usage(destination.parent).free > size + 512 * 1024**2, "Insufficient space")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        target = Path(temp) / "StoveGuard.zip"
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
            for name in sorted(files):
                package.write(folder / name, name)
        with zipfile.ZipFile(target) as package:
            require(len(package.infolist()) == len(files) and set(package.namelist()) == set(files), "Archive layout")
            for name, digest in files.items():
                with package.open(name) as stream:
                    require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, name)
        with target.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        target.rename(destination)
    print(f"Verified {destination} | {len(files)} files | SHA-256 {checksum}")


def check(folder, wheel=None, archive=None):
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
    verify_files(folder, sums, expected)
    runtime = release.get("runtime_sha256", {})
    verify_files(folder, runtime, {"StoveGuard/" + n for n in items if n.startswith("runtime/")})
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
    if archive:
        archive_release(folder, archive, {**sums, **runtime})
    print(f"PASS {__version__} | payload {len(items)} | SHA-256 {len(sums)+len(runtime)} | fusion weights 6 | wheel {bool(wheel)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "build/windows")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--archive", type=Path, help="Write and recheck an offline ZIP at a new path")
    options = parser.parse_args()
    check(options.folder, options.wheel, options.archive)

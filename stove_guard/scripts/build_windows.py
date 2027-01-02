"""Build an offline Windows distribution. Exclude databases, user media and caches."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "windows"
APP = OUT / "StoveGuard"
PY = APP / "runtime"


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dest, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "*.log", ".env", "direct_url.json",
                                                      "*.debug.pak", "*.debug.bin", "*.lib"))
    else:
        shutil.copy2(src, dest)


def runtime():
    base = Path(sys.base_prefix)
    for pattern in ["python*.exe", "python*.dll", "vcruntime*.dll", "LICENSE.txt", "DLLs"]:
        for source in base.glob(pattern):
            copy(source, PY / source.name)
    for item in (base / "Lib").iterdir():
        if item.name not in {"site-packages", "__pycache__", "test", "idlelib", "ensurepip"}:
            copy(item, PY / "Lib" / item.name)
    packages = Path(sys.prefix) / "Lib" / "site-packages"
    for item in packages.iterdir():
        if item.name.lower().startswith(("__editable__", "__pycache__", "stove_guard", "pip", "pyinstaller",
                                         "_pyinstaller", "pytest", "_pytest", "test")):
            continue
        if item.name.endswith(".pth") or item.name in {"example.py","isympy.py"}:
            continue
        copy(item, PY / "Lib" / "site-packages" / item.name)


def payload():
    # Enumerate this build's inputs, never old application files left by prior builds.
    selected = {Path("StoveGuard.exe")}

    def include(src, dest):
        selected.add(dest.relative_to(APP))
        copy(src, dest)

    package = ROOT / "src/stove_guard"
    for path in package.rglob("*"):
        relative = path.relative_to(package)
        if not path.is_file() or "__pycache__" in relative.parts:
            continue
        asset = relative.parts[0] in {"voice_assets", "demo_assets"} or relative.parts[:2] == ("web", "static")
        if path.suffix == ".py" or (asset and (path.suffix.lower() in {
                ".css", ".js", ".webp", ".md", ".json", ".txt", ".wav", ".glb"} or
                path.name in {"LICENSE", "kitchen-loop.mp4", "kitchen-loop.webm"})):
            include(path, APP / path.relative_to(ROOT))
    # The model panel needs only these public summaries, never local video reports.
    records = {"flame_refinement", "blue_comparison", "composite_comparison", "detector_benchmark",
               "flame_detail", "flame_context", "pot_refinement", "pot_precision"}
    evidence = APP / "docs/evidence"
    for name in sorted(records):
        include(ROOT / "docs/evidence" / (name + ".json"), evidence / (name + ".json"))
    for relative in ("round13_v2/r13v21_flame_scale.csv", "round15/cookware.csv",
                     "round14/profiles.json", "round14/ap.json", "round15/comparison.json", "round18/warm.json",
                     "round16/comparison.json", "round17/thresholds.json", "round18/comparison.json", "round18/pot_comparison.json", "round18/nist.json", "round18/r18_flame_n_42.csv", "round18/r18_flame_s_42.csv", "round18/r18_flame_r13_42.csv", "round18/r18_flame_n_73.csv", "round18/r18_cookware_42.csv"):
        include(ROOT / "docs/evidence" / relative, evidence / relative)
    # Aggregate evaluation summaries only. Never bundle source images or video.
    trials = ROOT / "docs/evidence/flame_trials"
    include(trials / "eipm_frozen/holdout_results.json", evidence / "flame_trials/eipm_frozen/holdout_results.json")
    edges = trials / "flame_edges_stage5"
    for name in ("sizes.json", "sources.json", "original/protocol.json", "original/original_dev.json",
                 "revised/protocol.json", "revised/revised_dev.json"):
        if (edges / name).is_file():
            include(edges / name, evidence / "flame_trials" / edges.name / name)
    narrow = trials / "flame_short_side_stage6"
    for name in ("protocol.json", "focus.json", "narrow_dev.json"):
        if (narrow / name).is_file():
            include(narrow / name, evidence / "flame_trials" / narrow.name / name)
    kitchen = trials / "flame_kitchen_stage6"
    for name in ("paired.json", "missing/protocol.json", "missing/missing_dev.json",
                 "boundary/protocol.json", "boundary/boundary_dev.json", "spurious/protocol.json",
                 "spurious/spurious_dev.json"):
        if (kitchen / name).is_file():
            include(kitchen / name, evidence / "flame_trials" / kitchen.name / name)
    pair = trials / "flame_blue_pair_stage4"
    for name in ("plan.json", "focus.json", "muted/protocol.json", "muted/muted_dev.json",
                 "unchanged/protocol.json", "unchanged/unchanged_dev.json"):
        if (pair / name).is_file():
            include(pair / name, evidence / "flame_trials" / pair.name / name)
    for key in ("recover", "extended", "medium", "burner", "balanced", "triple", "equal_k", "quad", "overlap", "quad_p",
                "independent", "screened", "family", "quad_q"):
        for split in ("dev", "ring39", "external35"):
            view = trials / "views" / f"{key}_{split}.json"
            if view.is_file():
                include(view, evidence / "flame_trials/views" / view.name)
    for name in ("groups_640.json", "groups_960.json"):
        if (trials / "flame_focus_0101" / name).is_file():
            include(trials / "flame_focus_0101" / name, evidence / "flame_trials/flame_focus_0101" / name)
    for folder, keys in (("reference", ("r18s",)),
                         ("flame_ab_0101", ("u2_640", "u2_960", "control", "stove")),
                         ("flame_focus_0101", ("recover", "dim")),
                         ("flame_precision_0101", ("rectangle",)),
                         ("flame_expand_0101", ("extended",)),
                         ("flame_warm_0101", ("warm",)),
                         ("flame_burner_0101", ("burner",)),
                         ("flame_transfer_next", ("transfer",)),
                         ("flame_oriented_next", ("oriented",)),
                         ("flame_family_stage4", ("family",)),
                         ("flame_screened_stage3", ("screened",)),
                         ("flame_independent_stage3", ("independent",)),
                         ("flame_overlap_stage2", ("overlap",)),
                         ("flame_medium_0101", ("medium",)),
                         ("flame_localize_0101", ("relabel", "box_dfl"))):
        for name in ["protocol.json", *(key + "_dev.json" for key in keys), *(key + ".csv" for key in keys)]:
            if (trials / folder / name).is_file():
                include(trials / folder / name, evidence / "flame_trials" / folder / name)
        for key in keys:
            record = trials / "checks" / (key + ".json")
            if record.is_file():
                include(record, evidence / "flame_trials/checks" / record.name)
    sys.path.insert(0, str(ROOT / "src"))
    from stove_guard.profiles import FLAME, FUSIONS, POT, IMAGE_TRIAL, IMAGE_SECONDARY, IMAGE_WARM, IMAGE_ORIENTED, IMAGE_OVERLAP, IMAGE_BURNER
    for required in [*FUSIONS["quad_p"], *FUSIONS["em_tta"], POT["r15"], "models/pretrained/yolo11n.pt"]:
        if not (ROOT / required).is_file():
            raise FileNotFoundError(f"完整离线版缺少权重 {required}")
    for model in [*FUSIONS["em_tta"], *FLAME.values(), *POT.values(), IMAGE_TRIAL, IMAGE_SECONDARY, IMAGE_WARM, IMAGE_ORIENTED, IMAGE_OVERLAP, IMAGE_BURNER,
                  "models/pretrained/yolo11n.pt", "models/runs/flame_v9_composite/weights/best.pt"]:
        if (ROOT / model).exists():
            include(ROOT / model, APP / model)
        elif model in (FLAME["r13"], POT["r15"], FLAME["v7"], POT["v2"], "models/pretrained/yolo11n.pt"):
            raise FileNotFoundError(model)
    for name in ["desktop.pyw", "client_ui.py", "client_status.py", "stove.ico"]:
        include(ROOT / "desktop" / name, APP / name)
    from stove_guard import __version__
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    for target, flag in [(APP / "StoveGuard.exe", "APP"), (OUT / "Setup.exe", "SETUP")]:
        stamp = OUT / "BuildVersion.cs"
        stamp.write_text(f'[assembly: System.Reflection.AssemblyVersion("{__version__}.0")]\n'
                         f'[assembly: System.Reflection.AssemblyFileVersion("{__version__}.0")]\n', encoding="utf8")
        resources = []
        if flag == "SETUP":
            manifest = OUT / "payload.txt"
            if not (PY / "pythonw.exe").is_file():
                raise FileNotFoundError("缺少桌面运行库，请先执行完整构建")
            files = [str(item) for item in selected]
            for path in PY.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(APP)
                if "__pycache__" in relative.parts or path.name in {".env", "direct_url.json"}:
                    continue
                if path.name.lower().endswith((".debug.pak", ".debug.bin", ".lib", ".db", ".pyc", ".log",
                                               ".sqlite", ".sqlite3", ".mp4", ".webm", ".avi", ".mov")):
                    continue
                files.append(str(relative))
            manifest.write_text("\n".join(sorted(files)), encoding="utf8")
            resources.append("/resource:" + str(manifest) + ",payload")
        subprocess.run([str(compiler), *resources, "/codepage:65001", "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                        "/reference:System.Windows.Forms.dll", "/define:" + flag,
                        "/win32icon:" + str(APP / "stove.ico"), "/out:" + str(target),
                        str(stamp), str(ROOT / "desktop/Launcher.cs")], check=True)

    checksums = {}
    for path in [OUT / "Setup.exe", manifest, *(APP / name for name in sorted(selected))]:
        with path.open("rb") as stream:
            checksums[path.relative_to(OUT).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    runtime_hashes = {}
    for relative in sorted(files):
        path = APP / relative
        if path.is_relative_to(PY):
            with path.open("rb") as stream:
                runtime_hashes[path.relative_to(OUT).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    (OUT / "release.json").write_text(json.dumps({
        "version": __version__, "payload_files": len(files),
        "application_sha256": checksums, "runtime_sha256": runtime_hashes,
    }, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("runtime", "app", "all"), default="all")
    args = parser.parse_args()
    if args.part != "app":
        runtime()
    if args.part != "runtime":
        payload()
    print(OUT)

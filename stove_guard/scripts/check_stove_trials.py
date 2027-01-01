"""CPU-only stove ring stress set and optional calibrated replay. Never changes deployed weights."""

import argparse
import json
import os
from pathlib import Path
import shutil

import yaml

from stove_guard.dataset_integrity import sha256
from stove_guard.profiles import FLAME, U2_STOVE

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/evidence/flame_ring_review.json"
SOURCE = ROOT / "data/incoming/roboflow_gas-stove-detetction__gas-stove-safety/train/images"
CHOICES = {
    "r18s": FLAME["r18s"], "u2_640": FLAME["r19-u2-640"],
    "control": "models/runs/flame_ab_0101/control/weights/best.pt",
    "stove": FLAME[U2_STOVE],
    "relabel": "models/runs/flame_localize_0101/relabel/weights/best.pt",
    "box_dfl": "models/runs/flame_localize_0101/box_dfl/weights/best.pt",
    "recover": "models/runs/flame_focus_0101/recover/weights/best.pt",
    "dim": "models/runs/flame_focus_0101/dim/weights/best.pt",
}


def prepare(folder):
    rows = json.loads(MANIFEST.read_bytes())
    if len(rows) != 39 or (len({r["id"] for r in rows}), len({r["sha256"] for r in rows}),
            sum(bool(r["boxes"]) for r in rows), sum(len(r["boxes"]) for r in rows)) != (39, 39, 15, 33):
        raise ValueError("Unexpected stress set")
    folder.mkdir(parents=True, exist_ok=False)
    for part in ("images", "labels"):
        (folder / part).mkdir()
    for row in rows:
        if Path(row["name"]).name != row["name"]:
            raise ValueError("Invalid source image")
        src = SOURCE / row["name"]
        if os.name == "nt":
            src = Path("\\\\?\\" + str(src))
        if sha256(src) != row["sha256"]:
            raise ValueError("Source image changed")
        name = f'ring_{int(row["id"])}'
        shutil.copyfile(src, folder / "images" / (name + src.suffix))
        labels = []
        for l, t, r, b in row["boxes"]:
            if not (0 <= l < r <= 300 and 0 <= t < b <= 300):
                raise ValueError("Invalid normalized review grid")
            labels.append(f"0 {(l+r)/600:.8f} {(t+b)/600:.8f} {(r-l)/300:.8f} {(b-t)/300:.8f}\n")
        (folder / "labels" / f"{name}.txt").write_text("".join(labels), encoding="utf8")
    path = folder / "ring.yaml"
    # Validator requires a train key. No training directory exists in this evaluation-only copy.
    path.write_text(yaml.safe_dump(dict(path=folder.as_posix(), train="disabled",
                                       val="images", names=["flame"]), allow_unicode=True), encoding="utf8")
    return path


def measure(key, data, out, video):
    import torch
    from ultralytics import YOLO
    from check_frame_evidence import REFERENCE, replay

    weights = ROOT / CHOICES[key]
    digest = sha256(weights)
    if key != "r18s":
        run = Path(CHOICES[key]).parts[2] if key != "u2_640" else "flame_ab_0101"
        record = json.loads((ROOT / "models/runs" / run / (key + "_dev.json")).read_bytes())
        if record["sha256"] != digest:
            raise ValueError("Incomplete or mismatched trial")
    opts = dict(data=str(data), split="val", imgsz=640, rect=True, batch=4, device="cpu",
                half=False, workers=0, iou=.70, plots=False, verbose=False, project=str(out))
    model = YOLO(str(weights))
    model.add_callback("on_val_start", lambda _: torch.set_num_threads(2))
    m = model.val(name=key, conf=.001, **opts)
    result = dict(model=key, weight_sha256=digest, manifest_sha256=sha256(MANIFEST),
                  map50=float(m.box.map50), map75=float(m.box.map75), map50_95=float(m.box.map))
    f = model.val(name=key + "_fixed", conf=.45, **opts)
    rows = list(f.box.image_metrics.values())
    counts = {k: sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn")}
    negatives = [r for r in rows if r["tp"] + r["fn"] == 0]
    if len(rows) != 39 or len(negatives) != 24 or counts["tp"] + counts["fn"] != 33:
        raise RuntimeError("Incomplete stress set")
    result["fixed"] = dict(**counts, false_positive_images=sum(int(r["fp"] > 0) for r in negatives))
    del model
    if video:
        ref = json.loads(REFERENCE.read_bytes())
        if sha256(video) != ref["video_sha256"]:
            raise ValueError("Incorrect video")
        result["video_sha256"] = ref["video_sha256"]
        result["replay"] = replay(video, ref, key, key == "r18s", "r15", 960, True,
                                  flame_path=CHOICES[key])
    if sha256(weights) != digest:
        raise ValueError("Weights changed")
    (out / f"{key}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(key, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", required=True, choices=CHOICES)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    import cv2
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    data = prepare(out / "ring39")
    for key in args.models:
        measure(key, data, out, args.video)

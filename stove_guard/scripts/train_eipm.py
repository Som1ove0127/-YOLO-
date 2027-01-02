"""Run only P, E, I and M on one locally frozen flame snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMON = dict(imgsz=640, epochs=40, patience=10, optimizer="AdamW", device=0,
              workers=2, amp=True, seed=42, deterministic=True, cache=False,
              cos_lr=True, warmup_epochs=2., warmup_bias_lr=.001, weight_decay=.0005,
              hsv_h=.002, hsv_s=.20, hsv_v=.20, plots=False, verbose=False, save=True,
              val=True, split="val", save_period=-1, exist_ok=False)
# Fresh COCO initialization, not the previous kitchen checkpoints. P retains its custom loss.
ARMS = {
    "P": ("yolo11s.pt", dict(batch=10, lr0=.00055, degrees=0., translate=.08, scale=.25,
                            mosaic=.25, close_mosaic=8)),
    "E": ("yolo11s.pt", dict(batch=10, lr0=.00055, degrees=2., translate=.05, scale=.15,
                            mosaic=0., close_mosaic=0)),
    "I": ("yolo11m.pt", dict(batch=6, lr0=.00035, degrees=2., translate=.10, scale=.28,
                            hsv_s=.25, hsv_v=.25, mosaic=.45, close_mosaic=6)),
    "M": ("yolo11s.pt", dict(batch=10, lr0=.00055, degrees=0., translate=.08, scale=.20,
                            box=8.5, dfl=1.65, mosaic=0., close_mosaic=0)),
}


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def record_overlap(trainer):
    loss = trainer.overlap_probe
    if loss.calls == 0 or trainer.model.criterion.bbox_loss is not loss:
        raise RuntimeError("P overlap loss inactive")
    with (trainer.save_dir / "overlap.csv").open("a", encoding="ascii") as stream:
        stream.write(f"{trainer.epoch+1},{loss.calls}\n")
    loss.calls = 0


def train(config, run, arm):
    from ultralytics import YOLO

    cfg = json.loads((run / "plan.json").read_bytes())["arms"][arm]
    model = YOLO(str(ROOT / cfg["initial"]))
    if arm == "P":
        if __package__:
            from .train_flame_overlap import install_overlap_loss
        else:
            from train_flame_overlap import install_overlap_loss
        model.add_callback("on_train_start", install_overlap_loss)
        model.add_callback("on_train_epoch_end", record_overlap)
    model.train(data=str(config), project=str(run), name=arm, **cfg["params"])
    if not (run / arm / "weights/best.pt").is_file():
        raise RuntimeError(f"{arm}: missing best checkpoint")


def queue(config, run):
    run.mkdir(parents=True, exist_ok=False)
    plan = dict(snapshot=config.parent.name, sha256=(config.parent / "SHA256.txt").read_text().split()[0],
                order=list(ARMS), source="COCO", selection="val", arms={})
    for arm, (file, params) in ARMS.items():
        initial = Path("models/pretrained") / file
        plan["arms"][arm] = dict(initial=initial.as_posix(), params={**COMMON, **params},
                                 initial_sha256=hashlib.sha256((ROOT / initial).read_bytes()).hexdigest(),
                                 loss="overlap" if arm == "P" else "standard")
    write(run / "plan.json", plan)
    status = dict.fromkeys(ARMS, "queued")
    for arm in ARMS:
        status[arm] = "running"
        write(run / "status.json", status)
        with (run / f"{arm}.log").open("wb") as log:
            result = subprocess.run([sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()),
                                     config.parent.name, "--arm", arm], stdout=log, stderr=subprocess.STDOUT,
                                    cwd=ROOT, check=False)
        status[arm] = "complete" if result.returncode == 0 else f"failed ({result.returncode})"
        write(run / "status.json", status)
    return int(any(v != "complete" for v in status.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("--arm", choices=list(ARMS))
    args = parser.parse_args()
    if not args.snapshot.startswith("eipm_") or Path(args.snapshot).name != args.snapshot:
        parser.error("Expected a local eipm_ snapshot name")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    config = ROOT / "data/frozen" / args.snapshot / "data.yaml"
    run = ROOT / "models/runs" / args.snapshot
    if args.arm:
        train(config, run, args.arm)
        return 0
    return queue(config, run)


if __name__ == "__main__":
    sys.exit(main())

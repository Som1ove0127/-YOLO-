"""Wait for this EIPM queue, then fine-tune its validation leader in separate directories."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from .train_eipm import ARMS, ROOT, train, write
else:
    from train_eipm import ARMS, ROOT, train, write

METRIC = "metrics/mAP50-95(B)"


def best(folder):
    with (folder / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = max((r for r in rows if math.isfinite(float(r[METRIC]))), key=lambda r: float(r[METRIC]))
    weights = folder / "weights/best.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return dict(arm=folder.name, epoch=int(row["epoch"]), epochs=int(rows[-1]["epoch"]),
                score=float(row[METRIC]), folder=folder.as_posix())


def decision(base, extra=None):
    if base["score"] >= .60:
        return None
    if extra is None:
        return 60
    if (extra["score"] < .60 and extra["score"] - base["score"] >= .005
            and extra["epoch"] > extra["epochs"] - 6):
        return 80
    return None


def wait_and_extend(run, ext, state):
    plan = json.loads((run / "plan.json").read_bytes())
    while True:
        current = json.loads((run / "status.json").read_bytes())
        if all(current[k] == "complete" for k in ARMS):
            break
        if not any(current[k] in ("running", "queued") for k in ARMS):
            raise RuntimeError(f"Cannot rank incomplete queue: {current}")
        time.sleep(15)
    leader = max((best(run / k) for k in ARMS), key=lambda record: record["score"])
    arm = leader["arm"]
    state.update(leader=leader, best=leader, stages=[])
    budget = leader["epochs"]
    target = decision(leader)
    while target:
        folder = ext / f"to{target}"
        folder.mkdir()
        parent = state["best"]
        initial = Path(parent["folder"]) / "weights/best.pt"
        cfg = plan["arms"][arm]
        params = dict(cfg["params"], epochs=target-budget, patience=0 if target == 60 else 8,
                      lr0=cfg["params"]["lr0"] * (.14 if target == 60 else .07),
                      warmup_epochs=1., warmup_bias_lr=.0001, mosaic=0., close_mosaic=0)
        arm_config = dict(initial=str(initial.relative_to(ROOT)), params=params, loss=cfg["loss"],
                          initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest())
        write(folder / "plan.json", dict(snapshot=run.name, sha256=plan["sha256"], parent=parent,
                                         selection="val", arms={arm: arm_config}))
        state.update(status="running", arm=arm, target=target, prior_epochs=budget)
        write(ext / "status.json", state)
        with (folder / f"{arm}.log").open("xb") as log:
            subprocess.run([sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()), run.name,
                            "--stage", str(target)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = best(folder / arm)
        budget += result["epochs"]
        state["stages"].append(result)
        if result["score"] > state["best"]["score"]:
            state["best"] = result
        target = decision(leader, result) if target == 60 else None
    state.update(status="complete", total_epochs=budget)
    write(ext / "status.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("--stage", choices=("60", "80"))
    args = parser.parse_args()
    if not args.snapshot.startswith("eipm_") or Path(args.snapshot).name != args.snapshot:
        parser.error("Expected a local eipm_ snapshot name")
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    run = ROOT / "models/runs" / args.snapshot
    ext = run / "extension"
    if args.stage:
        folder = ext / f"to{args.stage}"
        arm, = json.loads((folder / "plan.json").read_bytes())["arms"]
        if arm not in ARMS or (folder / arm).exists():
            raise RuntimeError(f"Unexpected or already started arm {arm}")
        train(ROOT / "data/frozen" / args.snapshot / "data.yaml", folder, arm)
        return
    ext.mkdir(exist_ok=False)
    state = dict(status="waiting", queue=run.name)
    write(ext / "status.json", state)
    try:
        wait_and_extend(run, ext, state)
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        write(ext / "status.json", state)
        raise


if __name__ == "__main__":
    main()

"""Repeat fixed-threshold validation on the entire dev set, then inspect overlapping single-target groups."""
import argparse
import json
import os
from pathlib import Path

if __package__:
    from . import flame_ab as ab, flame_focus as focus
else:
    import flame_ab as ab
    import flame_focus as focus

GROUPS = ab.ROOT / "docs/evidence/flame_focus_groups.json"
SIZES = dict(pot=127, weak=54, small=33)


def inspect(rows, groups):
    result = {}
    if set(groups) != set(SIZES):
        raise ValueError("Unexpected groups")
    for key, size in SIZES.items():
        names = groups[key]
        if len(names) != size or len(set(names)) != size:
            raise ValueError("Changed target group")
        items = [rows[n] for n in names]
        if any(row["tp"] + row["fn"] != 1 for row in items):
            raise ValueError("Expected exactly one target per image")
        result[key] = dict(images=size, hits=sum(int(row["tp"]) for row in items),
                           fp=sum(int(row["fp"]) for row in items))
    return result


def run(out, sizes, thresholds=(.45,), *, ap=False):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO

    focus.verify()
    groups = json.loads(GROUPS.read_bytes())
    out.mkdir(exist_ok=False, parents=True)
    for size, conf in ((s, c) for s in sizes for c in thresholds):
        suffix = str(size) if conf == .45 else f"{size}_conf{round(100 * conf)}"
        result = dict(group_sha256=ab.sha(GROUPS), split_sha256=ab.SPLITS["dev"][3],
                      val=dict(ab.VAL, conf=conf, imgsz=size), models={})
        if ap and conf == .45:
            sweep = dict(split_sha256=result["split_sha256"], val=dict(ab.VAL, imgsz=size), models={})
        for key in ("stove", "recover", "dim"):
            trial = ab.ROOT / "models/runs/flame_ab_0101" if key == "stove" else focus.RUN
            ref = json.loads((trial / f"{key}_dev.json").read_bytes())
            checkpoint = trial / key / "weights/best.pt"
            if ab.sha(checkpoint) != ref["sha256"] or ref["split_sha256"] != result["split_sha256"]:
                raise ValueError("Changed model or data")
            m = YOLO(str(checkpoint)).val(data=str(focus.BASE / "dev.yaml"), project=str(out),
                                          name=f"{key}_{suffix}", **result["val"])
            rows = m.box.image_metrics
            if size == 640 and conf == .45:
                ab.save(out / f"{key}_images.json", rows)
            counts = ab.operating_point(list(rows.values()), "dev", conf=conf)
            if size == 640 and conf == .45 and counts != ref["operating_point"]:
                raise ValueError("Cannot reproduce development results")
            result["models"][key] = dict(sha256=ref["sha256"], counts=counts, groups=inspect(rows, groups))
            if ap and conf == .45:
                metrics = YOLO(str(checkpoint)).val(data=str(focus.BASE / "dev.yaml"), project=str(out),
                                                    name=f"{key}_{suffix}_ap", **sweep["val"])
                box = metrics.box
                totals = (len(box.image_metrics), int(metrics.nt_per_image.sum()), int(metrics.nt_per_class.sum()))
                if totals != ab.SPLITS["dev"][:3] or ab.sha(checkpoint) != ref["sha256"]:
                    raise ValueError("Unexpected AP sweep inputs")
                sweep["models"][key] = dict(sha256=ref["sha256"], counts=totals, map50=float(box.map50),
                                            map75=float(box.map75), map50_95=float(box.map),
                                            ap_by_iou=[float(x) for x in box.all_ap[0]])
            print(key, size, result["models"][key], flush=True)
        if ap and conf == .45:
            ab.save(out / f"ap_{size}.json", sweep)
        ab.save(out / f"groups_{suffix}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sizes", type=int, choices=(640, 960), nargs="+", default=[640])
    parser.add_argument("--thresholds", type=float, choices=(.45, .50, .55), nargs="+", default=[.45])
    parser.add_argument("--ap", action="store_true", help="Separately evaluate AP at conf=0.001 for each size")
    args = parser.parse_args()
    if args.ap and .45 not in args.thresholds:
        parser.error("--ap requires 0.45 in --thresholds")
    run(args.out.resolve(), args.sizes, args.thresholds, ap=args.ap)

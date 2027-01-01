"""Secondary experiment with P frozen. Vary only image size; leave primary 640 scores untouched."""
import json
import os

if __package__:
    from . import train_flame_edges as trial
else:
    import train_flame_edges as trial

ab = trial.ab


def run():
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO

    trial.check("original")
    out = trial.audit.WORK/"sizes"
    out.mkdir(exist_ok=False)
    groups = json.loads(trial.groups.GROUPS.read_bytes())
    report = dict(sha256=trial.audit.P_HASH, dev=ab.SPLITS["dev"], group_sha256=ab.sha(trial.groups.GROUPS),
                  sizes={})
    for size in (640, 800, 960):
        opts = dict(ab.VAL, imgsz=size)
        def validate(tag, threshold):
            model = YOLO(str(trial.audit.START))
            m = model.val(data=str(trial.p.focus.BASE/"dev.yaml"), project=str(out), name=f"{tag}_{size}",
                          **dict(opts, conf=threshold))
            if (len(m.box.image_metrics), int(m.nt_per_image.sum()), int(m.nt_per_class.sum())) != ab.SPLITS["dev"][:3]:
                raise ValueError("Unexpected validation inputs")
            return m.box

        box = validate("ap", .001)
        rows = validate("fixed", .45).image_metrics
        counts = ab.operating_point(list(rows.values()), "dev")
        item = dict(val=opts, map50=float(box.map50), map75=float(box.map75), map50_95=float(box.map),
                    ap_by_iou=box.all_ap[0].tolist(), operating_point=counts,
                    groups=trial.groups.inspect(rows, groups))
        if size == 640:
            ref = json.loads((trial.p.RUN/"overlap_dev.json").read_bytes())
            if counts != ref["operating_point"] or abs(item["map50_95"] - ref["map50_95"]) > 1e-6:
                raise ValueError("Cannot reproduce P")
        report["sizes"][size] = item
        print(size, item, flush=True)
    trial.check("original")
    ab.save(out/"sizes.json", report)


if __name__ == "__main__":
    run()

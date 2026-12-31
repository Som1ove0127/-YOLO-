"""Fixed threshold checks on development images, separate from temporal replay."""
import math
import os

from compare_round14 import load, write, counts, predict, verify, ROOT, DEST, POT, sha
from stove_guard.profiles import FLAME, POT as COOKWARE

OUT = ROOT / "outputs/round17"


def wilson(k, n):
    """Nominal 95% interval for a proportion. Correlated frames are not independent."""
    if not 0 <= k <= n:
        raise ValueError((k, n))
    if not n:
        return None
    z = 1.95996398454
    p = k / n
    d = 1 + z*z/n
    middle = (p + z*z/(2*n))/d
    delta = z * math.sqrt((p*(1-p) + z*z/(4*n))/n)/d
    return [round(max(0., middle-delta), 6), round(min(1., middle+delta), 6)]


def measure(rows, threshold):
    r = counts(rows, threshold)
    for metric, errors in (("precision", "fp"), ("recall", "fn")):
        r[metric + "_ci"] = wilson(r["tp"], r["tp"] + r[errors])
    return r


def main():
    from ultralytics import YOLO

    verify()
    OUT.mkdir(exist_ok=True, parents=True)
    refs = load(ROOT / "docs/evidence/round14/profiles.json")
    reviewed = load(ROOT / "docs/evidence/round15/comparison.json")["cookware"]
    report = {}
    for task, catalog, keys, nms, levels, legacy in [
        ("flame", FLAME, ["v7", "r13"], .5, [.45, .30, .20], "flame_commons_12"),
        ("cookware", COOKWARE, ["v2", "r15"], .35, [.35, .30, .25], POT),
    ]:
        for key in keys:
            name = task + "_" + key
            digest = reviewed["best"] if key == "r15" else refs[name]["sha256"]
            path = ROOT / catalog[key]
            if sha(path.read_bytes()) != digest:
                raise ValueError(name)
            model = YOLO(str(path))
            entry = report[name] = dict(sha256=digest, nms=nms)
            for tag, base, split in [("val", DEST/task, "val"), ("test", DEST/task, "test"),
                                     ("prior", DEST.parent/legacy, "test")]:
                rows = predict(model, task, base, split, 1, nms=nms)
                scores = {f"{v:.2f}": measure(rows, v) for v in levels}
                if tag != "val":
                    old = (reviewed[tag] if key == "r15" else
                           refs[name]["new" if tag == "test" else "prior_single"])
                    if any(scores[f"{levels[0]:.2f}"][k] != old[k] for k in ("tp", "fp", "fn", "images")):
                        raise ValueError((name, tag, scores, old))
                entry[tag] = scores
                print(name, tag, {v: (s["tp"], s["fp"], s["fn"], s["empty_with_fp"])
                                  for v, s in scores.items()}, flush=True)
    from check_round13_v2 import run_detector
    detector = run_detector(verify(), ROOT / FLAME["r13"], .45, ROOT / COOKWARE["r15"], .35)
    for task, key, level in [("flame", "flame_r13", "0.45"), ("cookware", "cookware_r15", "0.35")]:
        row = report[key]["test"][level]
        if any(row[k] != v for k, v in detector[task].items()):
            raise ValueError("Unexpected detector results for " + task)
    write(OUT / "detector.json", detector)
    write(OUT / "thresholds.json", report)


if __name__ == "__main__":
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    main()

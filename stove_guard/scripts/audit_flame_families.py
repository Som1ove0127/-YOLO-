"""Count export-name families and capture dates. These proxies do not establish a unique kitchen ID."""
from collections import Counter, defaultdict
import csv
import json
import re
from pathlib import Path
import argparse

from PIL import Image

if __package__:
    from . import train_flame_independent as q
else:
    import train_flame_independent as q


def source_key(name):
    raw = re.sub(r"^(?:r20__)?u2__ex_|^upstream_(?:valid|test)__", "", name)
    return re.sub(r"_(?:valid|test)_", "_", raw.split(".rf.")[0], count=1)


def day(key):
    m = re.match(r"kitchen_safety_(?:PXL_)?(20\d{6})_", key)
    return m[1] if m else ""


def families(folder):
    result = defaultdict(list)
    for p in q.ab.images(folder/"images"):
        result[source_key(p.name)].append(p)
    return result


def count_boxes(path):
    return sum(bool(line.strip()) for line in q.ab.label(path).read_text(encoding="utf-8-sig").splitlines())


def describe(groups, held):
    return dict(files=sum(map(len, groups.values())), keys=len(groups), sizes=Counter(map(len, groups.values())),
                shared_keys=len(groups.keys() & held.keys()),
                known_days=Counter(day(k) for k in groups if day(k)),
                different_counts=sum(len({count_boxes(p) for p in paths}) > 1 for paths in groups.values()))


def matching_labels(data, rows):
    blocked = {source_key(r["name"]): len(r["old"])+len(r["added"]) for r in rows}
    shared = blocked.keys() & data.keys()
    flagged = [p for k in shared for p in data[k]]
    return blocked, dict(keys=len(shared), files=len(flagged),
                         fewer_boxes=sum(count_boxes(p) < blocked[source_key(p.name)] for p in flagged))


def run(out):
    q.verify_screened()
    dev, original, data = map(families, (q.DEV, q.TRAIN, q.SCREENED))
    review = json.loads((q.ROOT/"docs/evidence/flame_trials/flame_screened_stage3/conflicts.json").read_bytes())
    if review["summary"]["dev"] != list(q.ab.SPLITS["dev"]):
        raise ValueError("Wrong review set")
    blocked, overlap = matching_labels(data, review["rows"])
    base = q.SCREENED.parent
    reviewed = {source_key(p) for r in json.loads((base/"intake/decisions.json").read_bytes())
                if r["reason"] != "keep" for p in r["members"]}
    scenes = {source_key(r["train"]) for r in json.loads((q.SCREENED/"pairs.json").read_bytes())}
    reasons = {}
    for k, paths in data.items():
        reasons[k] = "|".join(tag for tag, match in [
            ("conflict", k in blocked), ("scene", k in scenes), ("review", k in reviewed),
            ("dev_key", k in dev), ("box_count", len({count_boxes(p) for p in paths}) > 1)
        ] if match)
    held = [p for k in data if reasons[k] for p in data[k]]
    out.mkdir(parents=True, exist_ok=False)
    report = dict(conflict_families=overlap, dev=describe(dev, {}),
                  hold_files=len(held), hold_keys=sum(bool(v) for v in reasons.values()),
                  hold_reasons=Counter(reasons[k] for k in data if reasons[k] for _ in data[k]), Q=describe(original, dev), N=describe(data, dev),
                  screened=q.N_SPLIT, development=q.ab.SPLITS["dev"])
    q.ab.save(out/"families.json", report)
    with (out/"groups.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "source_key", "variants", "capture_date_hint", "boxes", "different_counts", "conflict_family", "hold_reason", "sha256"])
        for key, paths in sorted(data.items()):
            counts = [count_boxes(p) for p in paths]
            for p, count in zip(paths, counts, strict=True):
                writer.writerow([p.relative_to(q.ROOT).as_posix(), key, len(paths), day(key), count,
                                 len(set(counts)) > 1, key in blocked, reasons[key], q.ab.sha(p)])
    repeated = [paths for paths in data.values() if len(paths) > 1]
    sheet = Image.new("RGB", (1080, 8*140), "#192633")
    for i, paths in enumerate(repeated[::max(1, len(repeated)//16)][:16]):
        for j, p in enumerate(paths):
            with Image.open(p) as image:
                sheet.paste(image.convert("RGB").resize((173, 134)), (i%2*540+174*j, i//2*140))
    sheet.save(out/"sample.jpg", quality=90)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())

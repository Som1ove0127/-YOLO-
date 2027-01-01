"""Screen additional flame annotations from upstream training partitions only."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import yaml
from PIL import Image, ImageDraw

if __package__:
    from . import flame_ab as ab, flame_focus as focus, train_flame_burner as burner
    from . import expand_flame_train as extra, audit_flame_rotations as rotate
else:
    import flame_ab as ab
    import flame_focus as focus
    import train_flame_burner as burner
    import expand_flame_train as extra
    import audit_flame_rotations as rotate

OUT = ab.ROOT/"outputs/flame_precision_next"
INPUT = ab.ROOT/"data/incoming/roboflow"
TASKS = ("general", "pot", "safety")


def references():
    paths = [focus.BASE/"dev/images", focus.BASE/"legacy/images", ab.SOURCE/"images/test",
             ab.ROOT/"data/processed/r19/extra_eval/images",
             ab.ROOT/"data/processed/r19/flame_u2/test/images",
             ab.ROOT/"data/external_test/round15/flame/images",
             ab.ROOT/"data/processed/round13_v2_1/flame/images/val"]
    for k in TASKS:
        for part in ("valid", "test"):
            folder = INPUT/extra.SOURCES[k][0]/part/"images"
            if folder.exists():
                paths.append(folder)
    files = [p for folder in paths for p in ab.images(folder)]
    reserve = json.loads((ab.ROOT/"docs/evidence/flame_ring_review.json").read_bytes())
    files.extend(ab.ROOT / "data/incoming/roboflow_gas-stove-detetction__gas-stove-safety/train/images" /
                 r["name"] for r in reserve)
    return files


def sheet(records):
    for start in range(0, len(records), 60):
        image = Image.new("RGB", (1440, 1260))
        for i, row in enumerate(records[start:start+60]):
            with Image.open(ab.ROOT/row["image"]) as im:
                frame = im.convert("RGB").resize((144, 210))
            draw = ImageDraw.Draw(frame)
            for label in row["labels"]:
                _, x, y, w, h = map(float, label.split())
                draw.rectangle(((x-w/2)*144, (y-h/2)*210, (x+w/2)*144, (y+h/2)*210), outline="lime")
            draw.text((0, 0), str(start+i), fill="white", stroke_width=1, stroke_fill="black")
            image.paste(frame, (i%10*144, i//10*210))
        image.save(OUT/f"sheet{start}.jpg", quality=93)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    held = references()
    train = ab.images(burner.DATA/"images")
    blocked = {extra.family(p) for p in held+train}
    unique = {ab.sha(p):p for p in held+train}
    with ThreadPoolExecutor(4) as pool:
        codes = np.stack(list(pool.map(rotate.codes, unique.values()))).reshape(-1)
    selected = []
    skipped = Counter()
    for k in TASKS:
        folder, cls = extra.SOURCES[k]
        if yaml.safe_load((INPUT/folder/"data.yaml").read_bytes())["names"][cls].lower() not in ("fire","flame"):
            raise ValueError("Unknown category")
        for p in ab.images(INPUT/folder/"train/images"):
            name = extra.family(p)
            if name in blocked or not ab.label(p).is_file():
                continue
            labels = extra.labels(p, cls)
            if not labels:
                continue
            digest = ab.sha(p)
            views = rotate.codes(p)
            if digest in unique or np.bitwise_count(codes ^ views[0]).min() <= 10:
                skipped[k] += 1
                continue
            blocked.add(name)
            codes = np.concatenate((codes, views))
            unique[digest] = p
            selected.append(dict(image=p.relative_to(ab.ROOT).as_posix(), sha256=digest,
                                 source=k, labels=labels, label_sha256=ab.sha(ab.label(p))))
    ab.save(OUT/"pool.json", selected)
    print(len(held), Counter(r["source"] for r in selected), skipped, ab.sha(OUT/"pool.json"), flush=True)
    sheet(selected)


if __name__ == "__main__":
    run()

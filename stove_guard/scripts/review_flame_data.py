"""Audit original flame splits and conservatively quarantine capture groups.

No image is moved and no replacement split is invented by this command.
"""
from collections import Counter, defaultdict
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from PIL import Image, ImageDraw

from stove_guard.dataset_integrity import capture_group, nearest_hashes, phash, sha256, source_family
from stove_guard.dataset_prepare_kitchen_safety import _io_path


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/flame-review"
    output.mkdir(parents=True, exist_ok=True)
    gc = root / "data/raw/gc_kitchen_annotation_v6_yolov8"
    items = []
    for split in ("train", "valid", "test"):
        for path in sorted((gc / split / "images").glob("*.jpg")):
            items.append(dict(path=str(path.relative_to(root)), split=split,
                              sha256=sha256(path), phash=phash(path),
                              family=source_family(path.stem), group=capture_group(path.stem)))
    groups = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)
    comparisons = []
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        ref = [i for i in items if i["split"] == a]
        query = [i for i in items if i["split"] == b]
        ds, ns = nearest_hashes([i["phash"] for i in query], [i["phash"] for i in ref])
        comparisons.append(dict(reference=a, query=b, images=len(query),
                                nearest_le2=sum(d <= 2 for d in ds), nearest_le8=sum(d <= 8 for d in ds),
                                exact_duplicates=sum(i["sha256"] in {r["sha256"] for r in ref} for i in query),
                                examples=[dict(query=query[k]["path"], reference=ref[ns[k]]["path"], distance=ds[k])
                                          for k in sorted(range(len(ds)), key=lambda k: ds[k])[:6]]))
    # Show non-DSC families, plus all-source acquisition distribution.
    paths = []
    for name, group in sorted(groups.items()):
        paths.extend((name, root / i["path"]) for i in group[::max(1, len(group)//6)][:6])
    sheet = Image.new("RGB", (960, ((len(paths)+3)//4)*210), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (name, path) in enumerate(paths):
        im = Image.open(path).convert("RGB"); im.thumbnail((236, 170))
        x, y = (k % 4)*240, (k//4)*210
        sheet.paste(im, (x, y)); draw.text((x, y+171), name[:37], fill="black")
    sheet.save(output / "capture_groups.jpg")
    report = dict(created_at=datetime.now(timezone.utc).isoformat(),
                  method="64-bit pHash PIL LANCZOS + OpenCV DCT, median includes DC, threshold <=8",
                  source="gc_kitchen_annotation v6, local user-provided export",
                  groups={g:dict(images=len(v), original_splits=dict(Counter(i['split'] for i in v))) for g,v in groups.items()},
                  comparisons=comparisons,
                  decision="Quarantine entire gc collection as development-only. DSC capture independence unresolved; do not create random or arbitrary frame-number holdouts.",
                  grouped_split_status="not_created_insufficient_independent_capture_evidence",
                  items=items)
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != 'items'}, ensure_ascii=False, indent=2))
    # Inspect v9 fire/gas semantics before choosing any cross-source evaluation.
    kitchen = root / "data/raw/kitchen_safety_system_v9_yolov8"
    by_class = defaultdict(list)
    for split in ("train", "valid", "test"):
        for label in sorted((kitchen / split / "labels").glob("*.txt")):
            with open(_io_path(label), encoding='utf-8') as handle:
                ids = {int(row.split()[0]) for row in handle.read().splitlines() if row.strip()}
            for cid in (4, 5, 6):
                if cid in ids:
                    by_class[cid].append(label)
    print('v9 candidate images', {k:len(v) for k,v in by_class.items()})
    selected = [(cid, p) for cid, v in sorted(by_class.items()) for p in v[::max(1,len(v)//8)][:8]]
    sheet = Image.new("RGB", (960, ((len(selected)+3)//4)*210), "white"); draw=ImageDraw.Draw(sheet)
    for k,(cid,label) in enumerate(selected):
        path=label.parent.parent / "images" / (label.stem+'.jpg')
        im=Image.open(_io_path(path)).convert('RGB'); im.thumbnail((236,170))
        x,y=(k%4)*240,(k//4)*210; sheet.paste(im,(x,y))
        draw.text((x,y+171), f'{cid} '+label.name[:29],fill='black')
    sheet.save(output/'v9_semantics.jpg')


if __name__ == '__main__':
    main()

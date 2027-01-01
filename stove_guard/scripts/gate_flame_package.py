"""Read-only intake for the second data package. Publish a separate, quarantined training candidate."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

if __package__:
    from . import train_flame_independent as q
else:
    import train_flame_independent as q

ab = q.ab
BASE = ab.ROOT/"outputs/deepseek_stage2"
EVAL_NODES = {"dev/flat", "r20/val", "r20/test", "u2/val", "u2/test", "u2c_test/flat", "ext15/flat"}
REVIEW = ab.ROOT/"docs/evidence/flame_trials/flame_overlap_stage2/visual_review.json"


def canonical(text):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if (cls != 0 or not 0 < w <= 1 or not 0 < h <= 1 or
                not w/2-1e-5 <= x <= 1-w/2+1e-5 or not h/2-1e-5 <= y <= 1-h/2+1e-5):
            raise ValueError("Invalid flame label")
        rows.append(tuple(round(v, 6) for v in (x, y, w, h)))
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate box")
    return tuple(sorted(rows))


def chroma(source, result):
    def channel(im):
        r, _, b = np.asarray(im.convert("RGB").resize((128, 128)), float).transpose(2, 0, 1)
        return (r-b).ravel()
    a, b = channel(source), channel(result)
    if min(a.std(), b.std()) < 1e-6:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def night(source, gamma, exposure):
    """All operations in RGB. Never feed RGB into a BGR encoder."""
    if not 1 <= gamma <= 3 or not .3 <= exposure <= 1:
        raise ValueError("Unexpected exposure")
    rgb = np.asarray(source.convert("RGB"), dtype=np.float32)/255.
    arr = 255.*exposure*rgb**gamma
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8))


def inspect_night(out, retained):
    manifest = BASE/"augmentation/preview/manifest.csv"
    folder = out/"low_light_review"
    folder.mkdir()
    checks = []
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["augmentation_type"] != "low_light":
                continue
            src = ab.ROOT/row["source_image"]
            preview = ab.ROOT/row["image_path"]
            if ab.sha(src) != row["source_sha256"]:
                raise ValueError("Night source changed")
            params = json.loads(row["augmentation_parameters"])
            with Image.open(src) as original, Image.open(preview) as old:
                before = chroma(original, old)
                # Rebuild a simple exposure control from the original. No labels or train use.
                dest = folder/preview.name
                night(original, params["gamma"], params["exposure"]).save(dest, quality=92)
                with Image.open(dest) as new:
                    after = chroma(original, new)
            checks.append(dict(file=preview.name, before=before, after=after,
                               source_in_candidate=row["source_sha256"] in retained))
    ab.save(out/"color_samples.json", checks)
    result = {"total": len(checks), "manifest_sha256": ab.sha(manifest)}
    for stage in ("before", "after"):
        values = [r[stage] for r in checks if r[stage] is not None]
        result[stage] = dict(measured=len(values), reversed=sum(v < 0 for v in values),
                             median=float(np.median(values)) if values else None)
    return result


def reason(rows, digest, held, blocked):
    if digest in held:
        return "exact_eval"
    if digest in blocked:
        return "review"
    if any(row[2] is None for row in rows):
        return "invalid"
    if len({row[2] for row in rows}) != 1:
        return "conflict"
    return ""


def prepare(out):
    pool = BASE/"train_clean_v1"
    scan = BASE/"audit/scan.jsonl"
    listing = pool/"image_list.csv"
    inputs = {p.name: ab.sha(p) for p in (listing, scan, REVIEW)}
    reviewed = json.loads(REVIEW.read_bytes())
    blocked = {reviewed["dev_candidates"]["scene_pair_sha256"][1]}
    blocked.update(r["sha256"] for r in reviewed["rows"] if "复核漏标" in r["review"])
    held = set()
    nodes = Counter()
    with scan.open(encoding="utf-8-sig") as f:
        for line in f:
            item = json.loads(line)
            node = item["dataset"]+"/"+item["split"]
            if node not in EVAL_NODES:
                continue
            digest = ab.sha(ab.ROOT/item["path"])
            if digest != item["sha256"]:
                raise ValueError("Changed evaluation file")
            held.add(digest)
            nodes[node] += 1
    if set(nodes) != EVAL_NODES or nodes["dev/flat"] != 754:
        raise ValueError("Incomplete held sets")
    groups = defaultdict(list)
    with listing.open(encoding="utf-8-sig", newline="") as f:
        files = [r["image"] for r in csv.DictReader(f) if not r["drop_reason"]]
    if (not files or len(files) != len(set(files)) or set(files) != {p.name for p in ab.images(pool/"images")}
            or {Path(k).stem for k in files} != {p.stem for p in (pool/"labels").glob("*.txt")}):
        raise ValueError("Image/label manifest mismatch")
    for name in sorted(files):
        path = pool/"images"/name
        label = ab.label(path).read_bytes()
        try:
            boxes = canonical(label.decode("utf-8-sig"))
        except ValueError:
            boxes = None
        groups[ab.sha(path)].append((path, label, boxes))
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "labels"):
        (out/folder).mkdir()
    retained = set()
    skipped = Counter()
    decisions = []
    for key, variants in groups.items():
        flag = reason(variants, key, held, blocked)
        if flag:
            skipped[flag] += 1
        else:
            path, label, _ = variants[0]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != key:
                raise ValueError("Source changed during intake")
            dest = out/"images"/path.name
            dest.write_bytes(data)
            ab.label(dest).write_bytes(label)
            retained.add(key)
        decisions.append(dict(sha256=key, reason=flag or "keep", members=[p.name for p, _, _ in variants]))
    ab.save(out/"decisions.json", decisions)
    manifest = q.focus.manifest(out)
    current = {ab.sha(p) for p in ab.images(out/"images")}
    if not current or current != retained or current & (held | blocked) or len(current) != manifest[0]:
        raise ValueError("Candidate failed verification")
    night_check = inspect_night(out, retained)
    if inputs != {p.name: ab.sha(p) for p in (listing, scan, REVIEW)}:
        raise ValueError("Input package changed during audit")
    report = dict(inputs=inputs, source_files=len(files), unique=len(groups), held=nodes,
                  duplicate_copies=len(files)-len(groups), excluded_groups=skipped,
                  conflicting_counts=sum(len({len(x[2]) for x in v if x[2] is not None})>1
                                         for v in groups.values()),
                  candidate=manifest, exact_eval_overlap=len(current & held), night=night_check,
                  augmented_in_train=0)
    (out/"candidate.yaml").write_text(yaml.safe_dump(dict(path=out.as_posix(), train="images",
            val=(q.DEV/"images").as_posix(), names=["flame"]), allow_unicode=True), encoding="utf8")
    ab.save(out/"intake.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out.resolve())

"""One training annotation change type at a time. Never rewrite source files."""
import argparse
import hashlib
import json
import shutil

import yaml

if __package__:
    from . import train_flame_edges as base, check_flame_edges as sources
else:
    import train_flame_edges as base
    import check_flame_edges as sources

ab, s, focus = base.ab, base.s, base.p.focus
WORK = ab.ROOT/"outputs/flame_stage6"
RUN = ab.ROOT/"models/runs/flame_kitchen_stage6"
EVIDENCE = base.REVIEW.parent.parent/RUN.name
ARMS = {"missing": (4, 1602), "boundary": (13, 1598), "spurious": (1, 1597)}


def review(name):
    text = (EVIDENCE/f"{name}.json").read_text(encoding="utf8")
    row = json.loads(text)
    if (row["source"] != s.SPLIT or row["grid"] != 640 or row["arm"] != name
            or len(row["files"]) != ARMS[name][0]):
        raise ValueError("Review scope changed")
    return row["files"], hashlib.sha256(text.encode()).hexdigest()


def correction(name, old, item):
    i, box = item["index"], item["xyxy"]
    if name == "spurious":
        if type(i) is not int or not 0 <= i < len(old) or len(old) < 2 or box != []:
            raise ValueError("Only remove a reviewed extra box")
        return base.revise(old[:i]+old[i+1:], [])
    if name not in ("missing", "boundary") or (i is None) != (name == "missing"):
        raise ValueError("Mixed interventions")
    return base.revise(old, [item])


def config(name):
    return dict(s.configuration(), path=(WORK/name).as_posix())


def prepare(name):
    s.check()
    data = WORK/name
    pending, digest = review(name)
    (data/"images").mkdir(parents=True, exist_ok=False)
    (data/"labels").mkdir()
    for src in ab.images(s.OUT/"images"):
        dst = data/"images"/src.name
        shutil.copyfile(src, dst)
        if src.name in pending:
            item = pending.pop(src.name)
            if (not s.families.source_key(src.name).startswith(("kitchen_safety_", "kitchen_detection_"))
                    or item["sha256"] != ab.sha(src) or item["label_sha256"] != ab.sha(ab.label(src))):
                raise ValueError("Unexpected training input")
            focus.write_labels(dst, correction(name, base.audit.boxes(src), item))
        else:
            shutil.copyfile(ab.label(src), ab.label(dst))
    if pending:
        raise ValueError("Review contains a non-training file")
    (data/"train.yaml").write_text(yaml.safe_dump(config(name), allow_unicode=True), encoding="utf8")
    ab.save(data/"proof.json", dict(review_sha256=digest, train=focus.manifest(data)))
    print(name, check(name), flush=True)


def check(name):
    base.check("original")
    data = WORK/name
    proof = json.loads((data/"proof.json").read_bytes())
    edits, digest = review(name)
    if (proof["train"] != focus.manifest(data) or proof["review_sha256"] != digest
            or proof["train"][:3] != [*s.SPLIT[:2], ARMS[name][1]]
            or yaml.safe_load((data/"train.yaml").read_bytes()) != config(name)):
        raise ValueError("Training split changed")
    for src, dst in zip(ab.images(s.OUT/"images"), ab.images(data/"images"), strict=True):
        if src.name != dst.name or ab.sha(src) != ab.sha(dst):
            raise ValueError("Images changed")
        if src.name in edits:
            expected = correction(name, base.audit.boxes(src), edits.pop(src.name))
            actual = [list(map(float, line.split())) for line in ab.label(dst).read_text().splitlines()]
            for row, box in zip(actual, expected, strict=True):
                if row[0] != 0 or any(abs(x-y) > 1e-6 for x,y in zip(row[1:], box, strict=True)):
                    raise ValueError("Unexpected label edit")
        elif ab.sha(ab.label(src)) != ab.sha(ab.label(dst)):
            raise ValueError("Unreviewed label changed")
    if edits:
        raise ValueError("Missing reviewed input")
    return proof["train"]


def compare():
    models = {"overlap": base.p.RUN, "original": base.RUN/"original"}
    control = json.loads((models["original"]/"protocol.json").read_bytes())
    for name in ARMS:
        spec = json.loads((RUN/name/"protocol.json").read_bytes())
        if spec != dict(control, splits={name: check(name), "dev": list(ab.SPLITS["dev"])},
                        review_sha256=review(name)[1]):
            raise ValueError("Protocol differs from control")
        models[name] = RUN/name
    base.compare_models(WORK/"focus", models)
    if __package__:
        from . import bootstrap_flame_kitchen as paired
    else:
        import bootstrap_flame_kitchen as paired
    sources.compare_sources(WORK/"sources", s.OUT, models, capture=paired.capture)
    paired.run(models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", *ARMS))
    mode = parser.parse_args().mode
    if mode == "compare":
        compare()
    else:
        prepare(mode)
        base.continue_p(mode, RUN/mode, WORK/mode, check, review(mode)[1])

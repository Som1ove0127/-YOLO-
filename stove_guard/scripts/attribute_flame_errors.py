"""Attribute localization errors without modifying predictions or computing synthetic AP."""
from collections import Counter
import json
import numpy as np
from stove_guard.flame_views import consensus, matrix

if __package__:
    from . import check_flame_open as branch
else:
    import check_flame_open as branch

ab, rank = branch.ab, branch.rank


def classify(target, proposal):
    """Axis-aligned diagnostics for an already matched pair, normalized by ground-truth size."""
    wh = target[2:4]-target[:2]
    size = proposal[2:4]-proposal[:2]
    shift = abs((proposal[:2]+proposal[2:4]-target[:2]-target[2:4])*.5)
    # Absolute displacement of opposite edges sums to max(2*|center error|, |size error|).
    components = np.concatenate([2*shift,abs(size-wh)])/np.tile(wh,2)
    return ("center_x","center_y","width","height")[components.argmax()]


def attribute(gt, pred):
    result = Counter()
    overlap = matrix(gt,pred)
    free = np.ones(len(gt),dtype=bool)
    for j,r in enumerate(pred):
        if r[4]<.30:
            break
        ids = np.flatnonzero(free & (overlap[:,j]>=.5))
        if not len(ids):
            result["fp_on_positive" if len(gt) else "fp_on_empty"] += 1
            continue
        i = ids[overlap[ids,j].argmax()]
        free[i] = False
        if overlap[i,j]>=.75:
            result["tight"] += 1
        else:
            result[classify(gt[i],r)] += 1
    result["missed"] = int(free.sum())
    return result


def run():
    cache = [rank.previous.pair.read(*rank.SOURCES[k])[1] for k in "EIPM"]
    counts = {k:Counter() for k in branch.groups.SOURCES}
    total = Counter()
    ref = json.loads((branch.OUT/"branches.json").read_bytes())["results"]["control"]
    for rows in zip(*cache,strict=True):
        first = rows[0]
        if any((r["name"],r["gt"])!=(first["name"],first["gt"]) for r in rows):
            raise ValueError("Mismatched predictions")
        gt = np.array(first["gt"],np.float32).reshape(-1,4)
        boxes = consensus(*(v for r in rows for v in rank.previous.pair.views(r)))
        stats = attribute(gt,boxes)
        counts[branch.groups.source(first["name"])].update(stats)
        total.update(stats)
    for name,row in counts.items():
        group = ref["sources"][name]
        fp = row["fp_on_empty"]+row["fp_on_positive"]
        if row["missed"]!=group["fn"] or fp!=group["fp"] or sum(row.values())-fp!=group["targets"]:
            raise ValueError("Changed group counts")
    report = dict(dev=ab.SPLITS["dev"],minimum_score=.30,minimum_iou=.50,tight_iou=.75,
                  branch_sha256=ab.sha(branch.OUT/"branches.json"),sources=counts,total=total)
    ab.save(branch.OUT/"errors.json",report)
    print(report)


if __name__=="__main__":
    run()

"""Compare score rescue, zoom localization and pan-assisted search on identical predictions."""
import json
import numpy as np
from stove_guard.flame_views import consensus, matrix
if __package__:
    from . import flame_cascade as stage
else:
    import flame_cascade as stage

OUT, ab = stage.OUT, stage.ab


def boxes(rows):
    return np.asarray(rows, np.float32).reshape(-1, 5)


def sorted_rows(rows):
    return rows[np.argsort(-rows[:,4], kind="stable")][:300]


def supported_score(base, views):
    """Give independent model support a bounded vote, even when some views missed."""
    if len(views) != 16:
        raise ValueError("Four models with four views each required")
    out = base.copy()
    votes = np.zeros((len(base),16), np.float32)
    for j, v in enumerate(views):
        if not len(v):
            continue
        ov = matrix(base,v)
        for i, overlaps in enumerate(ov):
            k = overlaps.argmax()
            if overlaps[k] >= .55:
                votes[i,j] = v[k,4] * overlaps[k]
                ov[:,k] = -1
    # Two distinct models must agree. Repeated views of just one model cannot boost it.
    support = np.sort(votes.reshape(len(base),4,4).max(2),axis=1)[:,-2]
    out[:,4] = np.maximum(out[:,4], np.sqrt(support*out[:,4]))
    return sorted_rows(out)


def local_boxes(crops):
    votes = []
    for tile in crops:
        a,b = boxes(tile["raw"]), boxes(tile["flip"])
        if not len(a) or not len(b):
            continue
        row = consensus(a,b)
        paired = (matrix(row,a).max(axis=1)>=.5) & (matrix(row,b).max(axis=1)>=.5)
        votes.extend(row[paired])
    if not votes:
        return boxes([])
    # Only the strongest pair from overlapping crops votes for a given location.
    ranked = sorted_rows(boxes(votes))
    overlap = matrix(ranked,ranked)
    keep = np.ones(len(ranked),bool)
    for i in range(len(ranked)):
        if keep[i]:
            keep[i+1:] &= overlap[i,i+1:] < .5
    return ranked[keep]


def merge(base, local, mode):
    if mode not in ("boost", "edges", "both", "new", "verify"):
        raise ValueError("Unexpected mode")
    if not len(local):
        return base.copy()
    out = base.copy()
    overlap = matrix(base,local)
    used = np.zeros(len(local),bool)
    for i, row in enumerate(overlap):
        j = int(np.argmax(row))
        if row[j] < .5:
            continue
        quality = local[j,4]
        agree = row[j]
        used[j] = True
        overlap[:,j] = -1
        if mode in ("edges","both","new") and quality >= .12:
            weight = min(.4, quality/(quality+base[i,4])*.6)
            out[i,:4] += (local[j,:4]-out[i,:4])*weight
        if mode == "verify" and quality >= .25 and agree >= .65:
            out[i,4] = max(out[i,4], np.sqrt(base[i,4]*quality*agree))
        elif mode in ("boost","both","new"):
            out[i,4] = max(out[i,4], np.sqrt(base[i,4]*quality))
    if mode == "new":
        nonduplicate = matrix(base,local).max(axis=0,initial=0) < .35
        extra = local[~used & nonduplicate].copy()
        extra[:,4] *= .5
        out = np.vstack((out,extra))
    return sorted_rows(out)


def compare():
    meta, items = stage.cached()
    record = json.loads((OUT/"tile_meta.json").read_bytes())
    if (record["models"] != meta or record["split"] != list(ab.SPLITS["dev"])
            or record["sha256"] != ab.sha(OUT/"tiles.json") or record["pot"] != stage.POT_SHA):
        raise ValueError("Changed cache")
    crops = json.loads((OUT/"tiles.json").read_bytes())
    jobs = {k: [] for k in ("baseline","support","boost","verify","edges","both","new","no_pan")}
    for key, item in items.items():
        raw = item["base"]
        selected = crops[key]["crops"]
        all_local = local_boxes(selected)
        for name, rows in jobs.items():
            if name == "baseline":
                pred = raw
            elif name == "support":
                pred = supported_score(raw,item["views"])
            elif name == "no_pan":
                pred = merge(raw,local_boxes([c for c in selected if c["window"][-1] == "fire"]),"new")
            else:
                pred = merge(raw,all_local,name)
            rows.append(dict(name=key, gt=item["gt"], raw=pred, flip=[]))
    results = {}
    for name, rows in jobs.items():
        value = stage.saved.scores.run(rows,"raw")
        point = value["operating"]["0.3"]
        results[name] = dict(map50=value["map50"], map75=value["map75"], map50_95=value["map50_95"],
                             ap_by_iou=value["ap_by_iou"], point=point)
        print(name, *[round(value[k]*100,3) for k in ("map50","map75","map50_95")],
              *[point["counts"][k] for k in ("tp","fp","fn","false_positive_images")],
              *[point["groups"][k]["hits"] for k in ("pot","weak","small")],flush=True)
    ref = json.loads((ab.ROOT/"docs/evidence/flame_trials/flame_oriented_next/added.json").read_bytes())
    if abs(results["baseline"]["map50_95"]-ref["results"]["EIKM"]["map50_95"]) > 1e-7:
        raise ValueError("Could not reproduce reference")
    ab.save(OUT/"ablation.json",dict(capture=record,results=results))


if __name__ == "__main__":
    compare()

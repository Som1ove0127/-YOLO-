"""Separate confidence-only rescue from localization. Do not adjust thresholds using external data."""
import json
import numpy as np
from stove_guard.flame_views import matrix
if __package__:
    from . import replay_flame_cascade as replay
else:
    import replay_flame_cascade as replay


def rescore(base, local, policy):
    out = base.copy()
    if not len(local):
        return out
    overlaps = matrix(base,local)
    for i, row in enumerate(overlaps):
        j = int(row.argmax())
        agree, score = row[j], local[j,4]
        if agree < .5:
            continue
        overlaps[:,j] = -1
        # Confidence and localization must agree on two input scales.
        if policy == "strict":
            signal = score * agree**2 if agree >= .75 else 0.
        elif policy == "stable":
            signal = score * agree**3
        elif policy == "bounded":
            signal = score * agree**2
            signal = min(signal, 2*base[i,4])
        else:
            raise ValueError("Unexpected policy")
        out[i,4] = max(base[i,4], np.sqrt(base[i,4]*signal))
    return replay.sorted_rows(out)


def compare():
    stage = replay.stage
    meta, items = stage.cached()
    record = json.loads((stage.OUT/"tile_meta.json").read_bytes())
    if record["models"] != meta or record["sha256"] != stage.ab.sha(stage.OUT/"tiles.json"):
        raise ValueError("Different capture")
    crops = json.loads((stage.OUT/"tiles.json").read_bytes())
    jobs = {k: [] for k in ("strict","stable","bounded","stable_no_pan","direct_k")}
    for key,item in items.items():
        selected = crops[key]["crops"]
        local = replay.local_boxes(selected)
        for name,rows in jobs.items():
            if name == "direct_k":
                # Reuse this control only for the full-image K multi-scale baseline.
                from stove_guard.flame_views import consensus
                pred = consensus(*item["views"][8:12])
            elif name == "stable_no_pan":
                fire = replay.local_boxes([x for x in selected if x["window"][-1]=="fire"])
                pred = rescore(item["base"],fire,"stable")
            else:
                pred = rescore(item["base"],local,name)
            rows.append(dict(name=key, gt=item["gt"], raw=pred, flip=[]))
    metrics = {}
    for name, rows in jobs.items():
        result = stage.saved.scores.run(rows,"raw")
        point = result["operating"]["0.3"]
        metrics[name] = dict(ap_by_iou=result["ap_by_iou"], point=point, map50_95=result["map50_95"])
        print(name, *[round(result[k]*100,3) for k in ("map50","map75","map50_95")],
              *[point["counts"][k] for k in ("tp","fp","fn","false_positive_images")],
              *[point["groups"][k]["hits"] for k in ("pot","weak","small")],flush=True)
    stage.ab.save(stage.OUT/"stability.json",dict(capture=record,results=metrics))


if __name__ == "__main__":
    compare()

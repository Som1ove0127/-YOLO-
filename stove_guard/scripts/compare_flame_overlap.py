"""Compare replacing one or more scale probes with P before any direct validation."""
import json
from stove_guard.flame_views import consensus
if __package__:
    from . import flame_cascade as stage, replay_flame_cascade as replay
else:
    import flame_cascade as stage
    import replay_flame_cascade as replay


def run():
    ab, out = stage.ab, stage.OUT
    inputs, dev = stage.cached()
    info, records = stage.saved.pair.read(out/"capture", "overlap", "flame_overlap_stage2")
    inputs["P"] = info
    tile = json.loads((out/"tile_meta.json").read_bytes())
    if tile["sha256"] != ab.sha(out/"tiles.json") or tile["pot"] != stage.POT_SHA:
        raise ValueError("Mismatched crop cache")
    crops = json.loads((out/"tiles.json").read_bytes())
    jobs = {name: [] for name in ("P", "EIP", "EIKP", "EIPM", "EIKMP", "verify", "verify_fire")}
    for row in records:
        key = row["name"]
        item = dev[key]
        if item["gt"] != row["gt"]:
            raise ValueError("Mismatched target")
        views = {k: item["views"][4*i:4*i+4] for i,k in enumerate("EIKM")}
        views["P"] = stage.saved.pair.views(row)
        for name, rows in jobs.items():
            if name.startswith("verify"):
                local = replay.local_boxes([r for r in crops[key]["crops"]
                                            if name == "verify" or r["window"][-1] == "fire"])
                pred = replay.merge(item["base"],local,"verify")
            else:
                pred = consensus(*(v for model in name for v in views[model]))
            rows.append(dict(name=key,gt=row["gt"],raw=pred,flip=[]))
    results = {}
    for name,rows in jobs.items():
        value = stage.saved.scores.run(rows,"raw")
        point = value["operating"]["0.3"]
        results[name] = dict(map50=value["map50"], map75=value["map75"], map50_95=value["map50_95"],
                             ap_by_iou=value["ap_by_iou"], point=point)
        print(name, *[round(value[k]*100,3) for k in ("map50","map75","map50_95")],
              *[point["counts"][k] for k in ("tp","fp","fn","false_positive_images")],
              *[point["groups"][k]["hits"] for k in ("pot","weak","small")],flush=True)
    ab.save(out/"overlap_views.json",dict(inputs=inputs,tiles=tile["sha256"],results=results))


if __name__ == "__main__":
    run()

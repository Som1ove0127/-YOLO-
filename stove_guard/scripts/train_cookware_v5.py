"""Fine-tune V2 on a source-balanced subset of its own training split only."""
from collections import defaultdict
import json
import random
import yaml
from scan_cookware import BASE, ROOT, OUT, POT, sha256, YOLO


def main():
    run = "pot_v5_clean"
    path = OUT / run
    if (ROOT/"models/runs"/run).exists() or path.exists():
        raise FileExistsError(run)
    data = json.loads((BASE/"preparation_manifest.json").read_text(encoding="utf8"))["items"]
    held = [x for x in data if x["split"] != "train"]
    forbidden = {x["group"] for x in held}
    hashes = {x["source_sha256"] for x in held}
    groups = defaultdict(list)
    for x in data:
        if x["split"] != "train" or x["group"] in forbidden or x["source_sha256"] in hashes:
            continue
        # Avoid ambiguous composite negatives. Prefer labelled native frames.
        if x["source_split"] == "train" and not x["cookware_boxes"]:
            continue
        groups[x["group"]].append(x)
    selected = []
    rng = random.Random(42)
    for name, group in sorted(groups.items()):
        rng.shuffle(group)
        group.sort(key=lambda x: x["source_split"] == "train")
        selected.extend(group[:40 if name.startswith("recording") else 1])
    pos = [x for x in selected if x["cookware_boxes"]]
    neg = [x for x in selected if not x["cookware_boxes"]]
    selected = rng.sample(pos, min(480, len(pos))) + rng.sample(neg, min(175, len(neg)))
    weights = ROOT/POT["v2"]
    paths = [BASE/x["output_image"] for x in selected]
    for x, p in zip(selected, paths, strict=True):
        if sha256(p) != x["source_sha256"]:
            raise ValueError(p)
    path.mkdir(parents=True)
    (path/"train.txt").write_text("\n".join(map(str,paths)),encoding="utf8")
    config = dict(path=str(path), train="train.txt", val=str(BASE/"images/val"), names=["cookware"])
    (path/"data.yaml").write_text(yaml.safe_dump(config),encoding="utf8")
    manifest = dict(initial=sha256(weights),images=len(paths),positives=sum(bool(x["cookware_boxes"]) for x in selected),
                    groups=len({x["group"] for x in selected}),files=[p.name for p in paths])
    (path/"split.json").write_text(json.dumps(manifest,indent=2))
    YOLO(weights).train(data=str(path/"data.yaml"),epochs=6,device=0,imgsz=640,batch=6,amp=False,
                        workers=0,optimizer="AdamW",lr0=.00010,freeze=12,seed=42,scale=.23,
                        degrees=5,mosaic=.1,close_mosaic=2,warmup_epochs=1,plots=False,
                        project=str(ROOT/"models/runs"),name=run)


if __name__ == "__main__":
    main()

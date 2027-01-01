"""Replay two checkpoints on aligned development tensors. No access to the test set."""
import argparse
import json
from pathlib import Path

import numpy as np

from stove_guard.flame_views import consensus, combine, matrix, weighted_consensus

if __package__:
    from . import flame_ab as ab, flame_precision
else:
    import flame_ab as ab
    import flame_precision


def read(folder, model, run):
    base = folder / f"{model}_640"
    meta = json.loads((base / "meta.json").read_bytes())
    expected = json.loads((ab.ROOT / "docs/evidence/flame_trials" / run / f"{model}_dev.json").read_bytes())
    if (meta["model"] != model or meta["size"] != 640 or meta["sha256"] != expected["sha256"]
            or meta["split_sha256"] != ab.SPLITS["dev"][3] or meta["boxes_sha256"] != ab.sha(base / "boxes.json")):
        raise ValueError("Changed model or split")
    items = json.loads((base / "boxes.json").read_bytes())
    if len(items) != 754 or len({x["name"] for x in items}) != 754 or any(len(x["scales"]) != 2 for x in items):
        raise ValueError("Expected 754 four-view records")
    return meta, items


def views(row):
    return [np.asarray(arr, dtype=np.float32).reshape(-1, 5)
            for arr in (row["raw"], row["flip"], *row["scales"])]


def compare(root, out):
    left, rows = read(root / "multi", "recover", "flame_focus_0101")
    right, others = read(root / "pair", "medium", "flame_medium_0101")
    alternatives = {"recover": [], "medium": [], "joint": [], "two_stage": [], "anchor": [], "balanced": [], "assist": []}
    for row, other in zip(rows, others, strict=True):
        if (row["name"], row["gt"]) != (other["name"], other["gt"]):
            raise ValueError("Batch alignment mismatch")
        a, b = views(row), views(other)
        x, y = consensus(*a), consensus(*b)
        assisted = x.copy()
        # E anchors decide ranking. Borrow the coordinates only when both agree.
        if len(y):
            overlaps = matrix(x, y)
            for i, overlap in enumerate(overlaps):
                j = overlap.argmax()
                if overlap[j] >= .5:
                    assisted[i, :4] = (x[i, :4] + y[j, :4]) / 2
                    assisted[i, 4] = .75 * x[i, 4] + .25 * y[j, 4]
                    overlaps[:, j] = -1
                else:
                    assisted[i, 4] *= .75
        assisted = assisted[np.argsort(-assisted[:, 4])]
        for name, pred in (("recover", x), ("medium", y), ("joint", consensus(*a, *b)),
                           ("two_stage", consensus(x, y)), ("anchor", combine(x, y)), ("balanced", weighted_consensus(*a, *b)), ("assist", assisted)):
            alternatives[name].append(dict(row, raw=pred))
    values = {}
    for key, items in alternatives.items():
        result = flame_precision.run(items, "raw")
        if key in ("recover", "medium"):
            frozen = json.loads((ab.ROOT / f"docs/evidence/flame_trials/views/{key}_dev.json").read_bytes())
            if abs(frozen["map50_95"] - result["map50_95"]) > 1e-6:
                raise ValueError("Failed to reproduce individual checkpoints")
        values[key] = {k: result[k] for k in ("map50", "map75", "map50_95", "ap_by_iou")}
        values[key]["operating"] = result["operating"]["0.3"]
        print(key, values[key]["map50"], values[key]["map75"], values[key]["map50_95"], flush=True)
    ab.save(out, dict(models=[left, right], methods=values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    compare(args.folder, args.out)

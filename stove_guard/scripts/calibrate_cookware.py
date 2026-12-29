"""Select an operating point on validation, then run it once on grouped test."""

import json

from compare_refinement import evaluate
from train_refinement import POT, ROOT, RUN, WEIGHTS
from ultralytics import YOLO

from stove_guard.dataset_integrity import sha256


def metrics(counts):
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


if __name__ == "__main__":
    trials = []
    weights = {"pot_v2": WEIGHTS["pot_v3"], "pot_v3": RUN / "pot_v3/weights/last.pt"}
    for key, path in weights.items():
        model = YOLO(path)
        for conf in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            stats = evaluate(model, POT, "val", conf)
            trials.append(
                {
                    "key": key,
                    "conf": conf,
                    **stats["counts"],
                    **metrics(stats["counts"]),
                }
            )
            print(trials[-1], flush=True)
    baseline = trials[0]
    best = max(
        (
            t
            for t in trials
            if t["recall"] >= baseline["recall"] - 0.015 and t["fp"] <= baseline["fp"]
        ),
        key=lambda t: t["f1"],
    )
    path = weights[best["key"]]
    test = evaluate(YOLO(path), POT, "test", best["conf"])
    report = {
        "selection": "highest validation F1 with FP <= baseline and recall drop <= .015, historical test already viewed",
        "validation": trials,
        "chosen": best,
        "sha256": sha256(path),
        "test": test,
        "metrics": metrics(test["counts"]),
    }
    (ROOT / "outputs/pot_calibration.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    precision = evaluate(YOLO(weights["pot_v2"]), POT, "test", 0.50)
    (ROOT / "outputs/pot_precision.json").write_text(
        json.dumps(precision, indent=2), encoding="utf8"
    )
    print(best, test["counts"])

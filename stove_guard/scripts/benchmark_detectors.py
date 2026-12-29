"""Reused evaluation splits. No scores from these files are blind field estimates."""

import argparse
import json

import ultralytics
from compare_refinement import evaluate
from train_refinement import BLUE, POT, ROOT, RUN, WEIGHTS, YOLO, sha256

from stove_guard.training import extract_detection_metrics

CASES = {
    "flame_v7": (BLUE, RUN / "flame_v7/weights/best.pt", 0.45),
    "flame_v9": (BLUE, RUN / "flame_v9_composite/weights/best.pt", 0.45),
    "pot_v2": (POT, WEIGHTS["pot_v3"], 0.35),
    "pot_v4": (POT, RUN / "pot_v4_focus/weights/best.pt", 0.35),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0", choices=["0"])
    args = parser.parse_args()
    out = ROOT / "outputs/benchmark_detectors"
    out.mkdir(exist_ok=True)
    report = {
        "scope": "Reused public development splits. Flame: 7 targets in one recording and 5 negatives. No independent field estimate.",
        "ultralytics": ultralytics.__version__,
        "imgsz": 640,
        "batch": 8,
        "models": {},
    }
    for name, (base, weights, conf) in CASES.items():
        model = YOLO(weights)
        if list(model.names.values()) != ["flame" if base == BLUE else "cookware"]:
            raise ValueError(model.names)
        data = {"weights": sha256(weights)}
        for split in ["val", "test"]:
            result = evaluate(model, base, split, conf)
            result.pop("rows")
            data[split] = result
        stats = YOLO(weights).val(
            data=str(base / "data.yaml"),
            split="test",
            imgsz=640,
            batch=8,
            device=args.device,
            workers=0,
            half=False,
            plots=True,
            project=str(out),
            name=name,
            exist_ok=True,
            verbose=False,
        )
        data["test_ap"] = extract_detection_metrics(stats)
        data["speed_ms"] = {k: round(float(v), 4) for k, v in stats.speed.items()}
        data["matrix"] = stats.confusion_matrix.matrix.tolist()
        report["models"][name] = data
        (out / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
        print(name, data, flush=True)


if __name__ == "__main__":
    main()

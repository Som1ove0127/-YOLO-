"""Run the actual three-model detector on a selected difficult kitchen segment."""

import argparse
import json
from pathlib import Path

import cv2

from stove_guard.dataset_integrity import sha256
from stove_guard.detector import DetectorConfig, StoveDetector
from stove_guard.visualization import draw_boxes

root = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    video = parser.parse_args().video
    digest = sha256(video)
    source = json.loads(
        (root / "docs/evidence/local_video_review.json").read_text(encoding="utf8")
    )
    if digest != source["inference"]["monitor_47s_recognition"]["video_sha256"]:
        raise ValueError("Expected original monitor_47s.mp4")
    out = root / "outputs/flame_upgrade"
    out.mkdir(exist_ok=True)
    report = {
        "video_sha256": digest,
        "scope": "Development sample, 5 fps, seconds [95,125), no ROI, no event or precision claims",
        "threshold": 0.45,
        "runs": {},
    }
    for tag, relative in [
        ("old", "gc_kitchen_v6_baseline_10ep_noamp/weights/best.pt"),
        ("v6_last", "flame_v6/weights/last.pt"),
    ]:
        weights = root / "models/runs" / relative
        detector = StoveDetector(
            DetectorConfig(
                weights=str(weights),
                device="0",
                use_flame_heuristic=False,
                coco_model=str(root / "models/pretrained/yolo11n.pt"),
                cookware_weights=str(
                    root
                    / "models/runs/kitchen_safety_pot_v2_grouped_30ep_noamp/weights/best.pt"
                ),
            )
        )
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        start = round(fps * 95)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        rows = []
        try:
            for i in range(150):
                idx = round(fps * (95 + i / 5))
                while start < idx:
                    if not cap.grab():
                        raise ValueError(start)
                    start += 1
                ok, im = cap.read()
                start += 1
                if not ok:
                    raise ValueError(idx)
                result = detector.detect(im, idx / fps)
                if (
                    not result.valid
                    or result.pot_present is None
                    or detector.mode != "custom"
                    or not detector.status()["person_backend_loaded"]
                ):
                    raise RuntimeError(result.error)
                rows.append(
                    {
                        "frame": idx,
                        "ts": round(idx / fps, 3),
                        "flame": result.flame_present,
                        "confidence": result.flame_confidence,
                        "boxes": [
                            b.as_list() for b in result.boxes if b.label == "flame"
                        ],
                    }
                )
                if i in [25, 50, 70, 80, 110, 140]:
                    cv2.imwrite(
                        str(out / f"{tag}_{i}.jpg"), draw_boxes(im, result.boxes)
                    )
        finally:
            cap.release()
        counts = [
            sum(x["flame"] for x in rows[a:b])
            for a, b in [(0, 45), (45, 90), (90, 150)]
        ]
        report["runs"][tag] = {
            "weights": relative,
            "sha256": sha256(weights),
            "positive_counts": counts,
            "rows": rows,
        }
        print(tag, counts)
    (out / "segment.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

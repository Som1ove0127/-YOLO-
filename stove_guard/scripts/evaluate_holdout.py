from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from stove_guard.dataset_audit import audit_dataset
from stove_guard.training import extract_detection_metrics


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate one trained YOLO detector on a held-out dataset split.")
    parser.add_argument("--data", required=True, help="YOLO dataset YAML with a held-out test split")
    parser.add_argument("--weights", required=True, help="Trained .pt weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="CUDA device index, or 'cpu'")
    parser.add_argument("--report", required=True, help="Output JSON report path")
    args = parser.parse_args()

    data_path = Path(args.data)
    weights_path = Path(args.weights)
    report_path = Path(args.report)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    if not weights_path.is_absolute():
        weights_path = project_root / weights_path
    if not report_path.is_absolute():
        report_path = project_root / report_path
    if not weights_path.is_file():
        print(f"Weights do not exist: {weights_path}", file=sys.stderr)
        return 2

    audit = audit_dataset(data_path)
    if not audit.passed or "test" not in audit.splits:
        print(json.dumps(audit.to_dict(), ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    from ultralytics import YOLO
    import ultralytics

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_path),
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        project=str(weights_path.parent.parent),
        name="holdout_test",
        plots=True,
    )
    report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "test",
        "interpretation": "held-out dataset split; not a home-kitchen field test",
        "data_yaml": str(data_path),
        "data_yaml_sha256": _sha256(data_path),
        "weights": str(weights_path),
        "weights_sha256": _sha256(weights_path),
        "class_names": audit.class_names,
        "image_count": audit.splits["test"].images,
        "ultralytics_version": ultralytics.__version__,
        "metrics": extract_detection_metrics(metrics),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

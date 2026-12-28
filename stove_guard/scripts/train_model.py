from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from stove_guard.dataset_audit import audit_dataset
from stove_guard.training import extract_detection_metrics, require_test_split


def _json_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Train, test, and export the project YOLO detector.")
    parser.add_argument("--data", default="data/processed/data.yaml")
    parser.add_argument("--base-model", default="models/pretrained/yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA device index, or 'cpu'")
    parser.add_argument("--project", default="models/runs")
    parser.add_argument("--name", default="stove_guard")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    base_model = Path(args.base_model)
    if not base_model.is_absolute():
        base_model = project_root / base_model
    output_root = Path(args.project)
    if not output_root.is_absolute():
        output_root = project_root / output_root

    audit = audit_dataset(data_path, expected_names=["flame", "person"])
    if not audit.passed:
        print(json.dumps(audit.to_dict(), ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    try:
        require_test_split(audit)
    except ValueError as exc:
        print(f"Training stopped: {exc}", file=sys.stderr)
        return 2
    if not base_model.is_file():
        print(f"Base model does not exist: {base_model}", file=sys.stderr)
        return 2
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1:
        print("epochs, imgsz, and batch must be positive (imgsz must be at least 32)", file=sys.stderr)
        return 2

    from ultralytics import YOLO

    model = YOLO(str(base_model))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        seed=42,
        deterministic=True,
        patience=20,
        cache=False,
        project=str(output_root),
        name=args.name,
        exist_ok=False,
        plots=True,
        val=True,
    )

    trainer = getattr(model, "trainer", None)
    best_weights = Path(getattr(trainer, "best", ""))
    if not best_weights.is_file():
        print("Training finished without a best.pt checkpoint.", file=sys.stderr)
        return 3

    best_model = YOLO(str(best_weights))
    test_metrics = best_model.val(data=str(data_path), split="test", imgsz=args.imgsz, device=args.device)
    onnx_path = best_model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=False)
    report = {
        "data_yaml": str(data_path),
        "class_names": audit.class_names,
        "base_model": str(base_model),
        "best_weights": str(best_weights),
        "onnx_model": str(onnx_path),
        "training": {
            "epochs_requested": args.epochs,
            "image_size": args.imgsz,
            "batch_size": args.batch,
            "device": args.device,
            "seed": 42,
        },
        "held_out_test_metrics": extract_detection_metrics(test_metrics),
    }
    report_path = best_weights.parent.parent / "test_metrics.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=_json_value) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=_json_value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

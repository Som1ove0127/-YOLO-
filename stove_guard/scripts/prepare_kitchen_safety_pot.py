from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from stove_guard.dataset_prepare_kitchen_safety import prepare_kitchen_safety_pot


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Prepare a grouped one-class cookware detection dataset from Kitchen Safety System v9.")
    parser.add_argument("--source", default="data/raw/kitchen_safety_system_v9_yolov8")
    parser.add_argument("--output", default="data/processed/kitchen_safety_pot_v2_grouped")
    args = parser.parse_args()
    source = Path(args.source)
    output = Path(args.output)
    if not source.is_absolute():
        source = project_root / source
    if not output.is_absolute():
        output = project_root / output
    try:
        report = prepare_kitchen_safety_pot(source, output)
    except (OSError, ValueError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 2
    summary = {key: value for key, value in report.items() if key != "items"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

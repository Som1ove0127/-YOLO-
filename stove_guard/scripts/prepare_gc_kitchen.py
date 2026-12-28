from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from stove_guard.dataset_prepare import prepare_gc_kitchen


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Prepare an auditable stove-state dataset from gc_kitchen_annotation v6.")
    parser.add_argument("--source", default="data/raw/gc_kitchen_annotation_v6_yolov8/data.yaml")
    parser.add_argument("--output", default="data/processed/gc_kitchen_stove_state_v2")
    args = parser.parse_args()
    source = Path(args.source)
    output = Path(args.output)
    if not source.is_absolute():
        source = project_root / source
    if not output.is_absolute():
        output = project_root / output
    try:
        report = prepare_gc_kitchen(source, output)
    except (OSError, ValueError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 2
    summary = {key: value for key, value in report.items() if key != "items"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

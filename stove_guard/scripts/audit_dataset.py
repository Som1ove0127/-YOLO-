from __future__ import annotations

import argparse
import json
from pathlib import Path

from stove_guard.dataset_audit import audit_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Check YOLO dataset paths, labels, image integrity, and split leakage.")
    parser.add_argument("--data", default="data/processed/data.yaml", help="Path to a YOLO dataset YAML")
    parser.add_argument("--report", default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    report = audit_dataset(args.data, expected_names=["flame", "person"])
    output = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    print(output)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(output + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

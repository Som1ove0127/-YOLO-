"""Small, testable helpers shared by the model-training CLI."""

from __future__ import annotations

from typing import Any


def require_test_split(audit_report: Any) -> None:
    if not audit_report.passed:
        raise ValueError("dataset audit failed; resolve all audit errors before training")
    if "test" not in audit_report.splits:
        raise ValueError("a held-out test split is required before training")


def extract_detection_metrics(metrics: Any) -> dict[str, float]:
    raw = getattr(metrics, "results_dict", metrics)
    if not isinstance(raw, dict):
        raise ValueError("metrics must be a mapping or expose a results_dict mapping")
    key_map = {
        "metrics/precision(B)": "precision",
        "metrics/recall(B)": "recall",
        "metrics/mAP50(B)": "map50",
        "metrics/mAP50-95(B)": "map50_95",
    }
    extracted: dict[str, float] = {}
    for source_key, target_key in key_map.items():
        if source_key in raw:
            value = raw[source_key]
            if hasattr(value, "item"):
                value = value.item()
            extracted[target_key] = float(value)
    if not extracted:
        raise ValueError("no supported detection metrics were found")
    return extracted

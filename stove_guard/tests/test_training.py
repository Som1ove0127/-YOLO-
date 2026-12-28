import pytest

from stove_guard.training import extract_detection_metrics, require_test_split


class _AuditReport:
    def __init__(self, passed, splits):
        self.passed = passed
        self.splits = splits


def test_training_requires_a_clean_dataset_with_a_held_out_test_split():
    require_test_split(_AuditReport(True, {"train": object(), "val": object(), "test": object()}))

    with pytest.raises(ValueError, match="held-out test split"):
        require_test_split(_AuditReport(True, {"train": object(), "val": object()}))
    with pytest.raises(ValueError, match="audit failed"):
        require_test_split(_AuditReport(False, {"train": object(), "val": object(), "test": object()}))


def test_extract_detection_metrics_uses_named_detection_metrics():
    raw = {
        "metrics/precision(B)": 0.81,
        "metrics/recall(B)": 0.76,
        "metrics/mAP50(B)": 0.84,
        "metrics/mAP50-95(B)": 0.53,
        "fitness": 0.53,
    }

    assert extract_detection_metrics(raw) == {
        "precision": 0.81,
        "recall": 0.76,
        "map50": 0.84,
        "map50_95": 0.53,
    }


def test_extract_detection_metrics_errors_when_metrics_are_unrecognized():
    with pytest.raises(ValueError, match="no supported detection metrics"):
        extract_detection_metrics({"fitness": 0.5})

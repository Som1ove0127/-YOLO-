import csv

from stove_guard.event_log import EventLogger
from stove_guard.risk import RiskResult, RiskState


def test_logger_records_only_transitions(tmp_path):
    path = tmp_path / "nested" / "events.csv"
    logger = EventLogger(path)
    logger.record(RiskResult(RiskState.SAFE, 0, False))
    logger.record(RiskResult(RiskState.UNATTENDED, 3, False))
    logger.record(RiskResult(RiskState.ALERT, 60, True, alert_triggered=True))
    logger.record(RiskResult(RiskState.ALERT, 61, True))
    logger.record(RiskResult(RiskState.SAFE, 0, False, alert_cleared=True))

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["event"] for row in rows] == ["alert_triggered", "alert_cleared"]
    assert rows[0]["state"] == "alert"
    assert rows[0]["elapsed_seconds"] == "60.0"
    assert rows[1]["event"] == "alert_cleared"


def test_logger_tracks_camera_availability_edges(tmp_path):
    path = tmp_path / "events.csv"
    logger = EventLogger(path)
    logger.record(RiskResult(RiskState.UNKNOWN, 0, False))
    logger.record(RiskResult(RiskState.UNKNOWN, 0, False))
    logger.record(RiskResult(RiskState.SAFE, 0, False))
    logger.record(RiskResult(RiskState.UNKNOWN, 0, False))

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["event"] for row in rows] == ["camera_restored", "camera_unavailable"]

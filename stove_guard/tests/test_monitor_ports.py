"""Exercise the real worker without loading a model or opening a camera."""
from unittest.mock import Mock

from stove_guard.evaluator import EpisodeRecorder
from stove_guard.service import MonitorService
from stove_guard.storage import Storage


def test_injected_pipeline_handles_open_failure_and_reuses_factories(tmp_path):
    db = Storage(tmp_path / "test.db")
    source = Mock(kind="file")
    source.open.side_effect = OSError("offline")
    make_source = Mock(return_value=source)
    make_detector = Mock(side_effect=lambda config, **kw: Mock(config=config, **kw))
    make_recorder = Mock(wraps=EpisodeRecorder)
    notifier = Mock()
    service = MonitorService(db, notifier, tmp_path, source_factory=make_source,
                             detector_factory=make_detector, recorder_factory=make_recorder)
    try:
        runtime = service._create_runtime({"id": 1, "source": "file:offline.mp4"})
        assert runtime.detector is runtime.temporal.detector
        make_detector.assert_called_once()
        make_recorder.assert_called_once()
        service._worker(runtime)
        assert runtime.latest["fault_kind"] == "source_unavailable"
        make_source.assert_called_once_with("file:offline.mp4")
        source.close.assert_called_once()
        assert db.health_logs()[0]["kind"] == "fault:source_unavailable"
        assert db.count_events() == 0
        service.images._image_detector = Mock()
        service.pause_monitor()
        assert service.images._image_detector is None
    finally:
        service.stop()
        db.close()

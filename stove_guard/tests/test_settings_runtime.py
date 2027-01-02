"""Contract for the settings used by both the desktop and web launchers."""
from argparse import Namespace
from contextlib import ExitStack
from unittest.mock import Mock

import pytest

from stove_guard.cli import _build, main
from stove_guard.service import SIMULATION_LIMITS
from stove_guard.temporal import TemporalConfig


def build(stack, root):
    _, db, _, notifier, service = _build(Namespace(root=root, no_sound=True))
    stack.callback(db.close)
    stack.callback(notifier.close)
    return service


def test_warning_import_once_and_desktop_reopen(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text("""warning:
  unattended_seconds: 30
  flame_vote_window_seconds: 2.5
  person_vote_window_seconds: 3.5
  flame_vote_ratio: 0.7
  person_vote_ratio: 0.8
  min_vote_samples: 4
  quiet_seconds: 150
""", encoding="utf8")
    with ExitStack() as stack:
        service = build(stack, tmp_path)
        assert service._temporal_config() == TemporalConfig()
        service.update_settings({"warning_seconds": 130, "sound_volume": 17})
    assert main(["import-warning", "--root", str(tmp_path), str(path)]) == 0
    with ExitStack() as stack:
        service = build(stack, tmp_path)
        assert service.thresholds().notice_seconds == 30
        assert service.thresholds().warning_seconds == 130
        assert service.monitor_limits("synthetic:1") == SIMULATION_LIMITS
        assert service.settings["sound_volume"] == 17
        assert service.settings["quiet_minutes"] == 2.5
        camera = service._create_runtime({"id": 1, "source": "synthetic:1"})
        assert camera.temporal.config == TemporalConfig(2.5, .7, 3.5, .8, 4)
        service.update_settings({"flame_vote_ratio": .75})
    with ExitStack() as stack:
        assert build(stack, tmp_path)._temporal_config().flame_ratio == .75


@pytest.mark.parametrize("field", ["min_vote_samples: 1.5", "person_vote_ratio: 0",
                                   "warning_seconds: 20", "flame_vote_ratio: .nan"])
def test_invalid_import_keeps_database_unchanged(tmp_path, field):
    path = tmp_path / "custom.yaml"
    path.write_text(f"warning:\n  unattended_seconds: 40\n  {field}\n", encoding="utf8")
    assert main(["import-warning", "--root", str(tmp_path), str(path)]) == 1
    with ExitStack() as stack:
        assert build(stack, tmp_path).storage.get_settings() == {}


def test_in_flight_votes_are_not_silently_reset(tmp_path):
    with ExitStack() as stack:
        service = build(stack, tmp_path)
        service._runtimes["1"] = Mock(is_running=lambda: True)
        with pytest.raises(ValueError, match="投票"):
            service.update_settings({"min_vote_samples": 5, "sound_volume": 1})
        assert service.storage.get_settings() == {}

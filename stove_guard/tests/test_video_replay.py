"""Replay timing, EOF semantics and single-source resource isolation."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from stove_guard.sources import FileSource, source_from_spec
from stove_guard.web.defense import probe_video


def make_video(path: Path, frames: int = 20, fps: float = 10) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
    assert writer.isOpened()
    try:
        for i in range(frames):
            writer.write(np.full((120, 160, 3), 70 + i % 100, dtype=np.uint8))
    finally:
        writer.release()
    return path.read_bytes()


def test_file_replay_skips_encoded_frames_to_keep_wall_time(tmp_path, monkeypatch):
    path = tmp_path / "clip.avi"
    make_video(path)
    now = [100.0]
    monkeypatch.setattr("stove_guard.sources.time.monotonic", lambda: now[0])
    source = FileSource(path, loop=False)
    source.open()
    try:
        first = source.read()
        assert first.annotations is None
        now[0] = 100.8
        later = source.read()
        assert later.meta["position_seconds"] == pytest.approx(.8, abs=.1)
        assert later.meta["duration_seconds"] == 2
        now[0] = 102.1
        assert source.read() is None
        assert source.ended
    finally:
        source.close()


def test_file_source_explicit_prefix_is_not_part_of_windows_path(tmp_path):
    path = tmp_path / "clip.avi"
    for prefix in ("file:", "fileonce:"):
        source = source_from_spec(prefix + str(path))
        assert source.path == path
        assert source.loop is False


def test_video_probe_checks_real_decode_and_duration(tmp_path):
    path = tmp_path / "clip.avi"
    make_video(path)
    metadata = probe_video(path)
    assert metadata["duration_seconds"] == 2
    assert metadata["width"] == 160
    path.write_bytes(b"not actually a video")
    with pytest.raises(ValueError):
        probe_video(path)


def test_decoder_failure_is_not_reported_as_successful_end(tmp_path):
    class BrokenCapture:
        def get(self, prop):
            return 2
        def read(self):
            return False, None

    source = FileSource(tmp_path / "broken.avi", fps=10, loop=False, realtime=False)
    source._cap = BrokenCapture()
    source._frame_count = 20
    assert source.read() is None
    assert not source.ended


def test_pause_and_speed_preserve_media_clock(tmp_path, monkeypatch):
    path = tmp_path / "clock.avi"
    make_video(path, frames=100)
    now = [10.0]
    monkeypatch.setattr("stove_guard.sources.time.monotonic", lambda: now[0])
    source = FileSource(path, loop=False)
    source.open()
    try:
        now[0] = 11
        source.control(paused=True)
        now[0] = 30
        assert source.read().meta["position_seconds"] == pytest.approx(1, abs=.1)
        source.control(paused=False, speed=2)
        now[0] = 31
        assert source.read().meta["position_seconds"] == pytest.approx(3, abs=.1)
        with pytest.raises(ValueError):
            source.control(speed=100)
    finally:
        source.close()


@pytest.mark.parametrize("points", [[], [[0,0],[1,1],[1,0],[0,1]], [[0,0],[.5,.5],[1,1]], [[0,0],[1,0],[1,0]], [[0,0],[2,0],[1,1]]])
def test_polygon_rejects_empty_crossed_degenerate_or_invalid_coordinates(points):
    import json
    from stove_guard.web.defense_media import parse_polygon
    with pytest.raises(ValueError):
        parse_polygon(json.dumps(points))


def test_polygon_accepts_ordered_concave_region():
    import json
    from stove_guard.web.defense_media import parse_polygon
    points = [[0,0],[1,0],[.5,.5],[1,1],[0,1]]
    assert parse_polygon(json.dumps(points)) == points

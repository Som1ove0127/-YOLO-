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

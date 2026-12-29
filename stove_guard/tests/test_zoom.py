import numpy as np

from stove_guard.detector import Box, DetectorConfig, StoveDetector, Zone
from stove_guard.sources import FramePacket
from stove_guard.temporal import TemporalFilter

FRAME = np.full((200, 400, 3), 100, dtype=np.uint8)
ZONE = Zone.from_dict([[0.25, 0.25], [0.5, 0.25], [0.5, 0.75], [0.25, 0.75]])


class Backend:
    def class_names(self):
        return {0: "flame"}

    def __init__(self):
        self.full = []
        self.crop = [(0, 0.8, (30, 30, 60, 60))]

    def predict(self, image, conf):
        if image.shape == FRAME.shape:
            return self.full
        assert image.shape == (140, 140, 3)
        if self.crop is None:
            raise RuntimeError
        return self.crop


def setup_detector():
    detector = StoveDetector(DetectorConfig(stove_zoom=True), ZONE, backend=Backend())
    detector._mode = "custom"
    return detector


def test_reprojection_and_vote():
    detector = setup_detector()
    filt = TemporalFilter(detector)

    def step(i):
        return filt.process(FramePacket(FRAME, i / 5, i), i / 5)

    assert not step(0).boxes
    assert not step(1).boxes
    third = step(2)
    assert third.boxes == (Box(110, 60, 140, 90, 0.8, "flame"),)
    assert not third.flame
    step(3)
    fifth = step(4)
    assert fifth.flame and fifth.flame_source == "stove_zoom"
    detector._backend.crop = []
    assert not step(5).boxes


def test_skip_and_failure():
    d = setup_detector()
    d._backend.full = [(0, 0.8, (110, 60, 140, 90))]
    assert d.detect(FRAME, 0).flame_present
    d._backend.full = []
    for z in (None, Zone.from_dict([[0, 0], [1, 0], [1, 1], [0, 1]])):
        d.set_zones(z, None)
        assert d.detect(FRAME, 1).local_candidate is None
    assert d.status()["zoom_calls"] == 0
    d.set_zones(ZONE, None)
    d._backend.crop = None
    assert d.detect(FRAME, 2).valid
    assert d.status()["zoom_errors"] == 1


def test_reject_margin_weak_and_non_flame():
    d = setup_detector()
    d._backend.crop = [
        (0, 0.9, (0, 0, 10, 10)),
        (0, 0.54, (30, 30, 60, 60)),
        (1, 0.92, (30, 30, 60, 60)),
    ]
    assert d.detect(FRAME, 0).local_candidate is None
    d.config = d.config.copy(flame_conf=0.95)
    d._backend.crop = [(0, 0.9, (30, 30, 60, 60))]
    assert d.detect(FRAME, 1).local_candidate is None


def test_break_streak():
    f = TemporalFilter()
    b = Box(10, 10, 30, 30)
    for other, t in [(None, 0.4), (Box(60, 60, 80, 80), 0.4), (b, 0.2), (b, 1.2)]:
        f.reset()
        assert not f._confirm_local(b, 0)
        assert not f._confirm_local(b, 0.2)
        assert not f._confirm_local(other, t)
        assert not f._confirm_local(b, t + 0.2)
    f._reset_votes()
    assert not f._confirm_local(b, 1.6)


class BlueBackend:
    def class_name(self, index):
        return "flame"

    def predict(self, image, conf):
        return [(0, 0.65, (110, 60, 140, 90))]


def test_blue_review_requires_primary_location_color_threshold_and_streak():
    d = setup_detector()
    d.config = d.config.copy(blue_weights="test.pt")
    d._blue_backend = BlueBackend()
    d._backend.full = [(0, 0.22, (110, 60, 140, 90))]
    assert d.detect(FRAME, 0).local_candidate is None
    blue = FRAME.copy()
    blue[60:90, 110:140] = (255, 80, 10)
    d._backend.full = [(0, 0.22, (160, 60, 190, 90))]
    assert d.detect(blue, 0).local_candidate is None
    d._backend.full = [(0, 0.22, (110, 60, 140, 90))]
    d.config = d.config.copy(flame_conf=0.7)
    assert d.detect(blue, 0).local_candidate is None
    d.config = d.config.copy(flame_conf=0.45)
    f = TemporalFilter(d)
    results = [f.process(FramePacket(blue, i / 5, i), i / 5) for i in range(5)]
    assert not any(o.boxes for o in results[:2])
    assert results[-1].flame and results[-1].flame_confidence == 0.65
    assert d.status()["blue_calls"] == 8


def test_failed_auxiliary_does_not_retry_each_frame():
    d = setup_detector()
    d.config = d.config.copy(blue_weights="test.pt")
    d._backend.full = [(0, 0.22, (110, 60, 140, 90))]
    d._blue_backend = object()
    assert d.detect(FRAME, 0).valid
    assert d.status()["blue_failed"]
    assert d.detect(FRAME, 1).local_candidate
    assert d.status()["blue_calls"] == 1


def test_primary_corroborates_same_local_run_without_filling_gaps():
    d = setup_detector()
    filt = TemporalFilter(d)
    for i in range(2):
        assert not filt.process(FramePacket(FRAME, i / 5, i), i / 5).flame
    d._backend.full = [(0, 0.8, (110, 60, 140, 90))]
    assert filt.process(FramePacket(FRAME, 0.4, 2), 0.4).flame
    filt.reset()
    d._backend.full = []
    for i in range(2):
        filt.process(FramePacket(FRAME, i / 5, i), i / 5)
    d._backend.full = [(0, 0.8, (160, 60, 190, 90))]
    assert not filt.process(FramePacket(FRAME, 0.4, 2), 0.4).flame
    d._backend.full = []
    d._backend.crop = []
    assert not filt.process(FramePacket(FRAME, 0.6, 3), 0.6).boxes

"""Frame-local overlays must never fabricate or retain detected objects."""

import numpy as np

from stove_guard.detector import Box, Zone
from stove_guard.sources import FramePacket, SceneSegment, SyntheticSource
from stove_guard.temporal import Observation, TemporalFilter, overlay
from stove_guard.visualization import box_colour, draw_boxes


def test_empty_frame_has_no_fixed_detection_or_zone_boxes():
    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    zone = Zone(((.1, .1), (.9, .1), (.9, .9), (.1, .9)))
    rendered = overlay(frame, Observation(1, True, False, False), zone, zone)
    assert np.array_equal(rendered, frame)
    assert rendered is not frame


def test_boxes_are_class_coloured_and_disappear_on_next_empty_frame():
    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    boxes = tuple(Box(x, 40, x + 45, 110, .88, label) for x, label in ((10, "flame"), (85, "person"), (160, "cookware")))
    rendered = overlay(frame, Observation(1, True, True, True, boxes=boxes))
    for box in boxes:
        assert tuple(rendered[110, int(box.x1) + 20]) == box_colour(box.label)
    assert len({box_colour(b.label) for b in boxes}) == 3
    assert np.array_equal(overlay(frame, Observation(2, True, False, False)), frame)
    assert np.all(frame == 100), "Annotation must not alter the capture buffer."


def test_invalid_observation_does_not_show_partial_boxes():
    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    observation = Observation(1, False, False, False, boxes=(Box(10, 40, 70, 100, .9, "person"),))
    assert np.array_equal(overlay(frame, observation), frame)


def test_calibration_guides_are_opt_in():
    frame = np.full((160, 240, 3), 100, dtype=np.uint8)
    zone = Zone(((.1, .1), (.9, .1), (.9, .9), (.1, .9)))
    assert not np.array_equal(overlay(frame, Observation(1, True, False, False), zone, show_zones=True), frame)


def test_offscreen_and_degenerate_boxes_are_safe():
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    result = draw_boxes(frame, [Box(-10, -10, 40, 25, .8, "person"), Box(80, 70, 90, 80, .8, "flame")])
    assert result.shape == frame.shape
    assert result.any()


def test_scripted_scene_only_annotates_present_objects():
    source = SyntheticSource(width=640, height=360)
    pipeline = TemporalFilter()
    for seq, (flame, person, pot) in enumerate(((True, True, True), (True, False, True), (False, False, False))):
        frame, ann = source.render(SceneSegment(t=0, flame=flame, person=person, pot=pot), 0, seq)
        observation = pipeline.process(FramePacket(frame, 100 + seq, seq, annotations=ann), now=100 + seq)
        assert observation.valid and observation.simulated
        assert {b.label for b in observation.boxes} == {label for label, present in (("flame", flame), ("person", person), ("cookware", pot)) if present}
        assert all(0 <= b.x1 < b.x2 <= 640 and 0 <= b.y1 < b.y2 <= 360 for b in observation.boxes)


def test_scripted_empty_sequence_remains_live_but_repeated_frame_is_frozen():
    source = SyntheticSource(width=320, height=180)
    pipeline = TemporalFilter()
    segment = SceneSegment(t=0, flame=False, person=False, pot=False)
    for seq in range(35):
        frame, ann = source.render(segment, seq * .1, seq)
        observation = pipeline.process(FramePacket(frame, 100 + seq * .1, seq, ann), now=100 + seq * .1)
        assert observation.valid
    frozen = [pipeline.process(FramePacket(frame, 110 + i * .1, i, ann), now=110 + i * .1) for i in range(12)]
    assert any(not o.valid and o.fault_kind == "frozen" and o.simulated for o in frozen)

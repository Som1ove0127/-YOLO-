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
        observation = pipeline.process(FramePacket(frame, 100 + seq * .1, seq, ann, {"source": "synthetic"}), now=100 + seq * .1)
        assert observation.valid
    frozen = [pipeline.process(FramePacket(frame, 110 + i * .1, i, ann), now=110 + i * .1) for i in range(12)]
    assert any(not o.valid and o.fault_kind == "frozen" and o.simulated for o in frozen)


def test_3d_playback_has_no_global_brightness_or_noise_animation():
    source = SyntheticSource(width=640, height=360)
    segment = SceneSegment(t=0, flame=True, person=True, pot=True)
    first, _ = source.render(segment, 0, 0)
    second, _ = source.render(segment, 9, 99)
    assert np.array_equal(first, second)
    second[:] = 0
    again, _ = source.render(segment, 10, 100)
    assert np.array_equal(first, again), "Callers must not mutate cached render assets."


def test_3d_assets_are_complete_decodable_and_hash_matched():
    import hashlib
    import itertools
    from stove_guard.demo_scene import ASSET_ROOT, scene_manifest
    manifest = scene_manifest()
    assert set(manifest["states"]) == {"".join(map(str, bits)) for bits in itertools.product((0, 1), repeat=3)}
    for key, name in manifest["states"].items():
        assert hashlib.sha256((ASSET_ROOT / name).read_bytes()).hexdigest() == manifest["assets_sha256"][name]
        frame, ann = SyntheticSource(width=640, height=480).render(
            SceneSegment(0, flame=key[0] == "1", pot=key[1] == "1", person=key[2] == "1"), 0, 0)
        assert frame.shape == (480, 640, 3)
        # 16:9 geometry is letterboxed, never stretched for legacy 4:3 callers.
        assert np.all(frame[:60] == [24, 28, 30])
        for box in (ann.flame_box, ann.pot_box, *ann.person_boxes):
            if box:
                assert 0 <= box[0] < box[2] <= 640 and 60 <= box[1] < box[3] <= 420


def test_script_heartbeat_does_not_bypass_black_or_repeated_sequence_checks():
    pipeline = TemporalFilter()
    source = SyntheticSource(width=320, height=180)
    frame, ann = source.render(SceneSegment(0, flame=False, person=False), 0, 0)
    for seq in range(15):
        assert pipeline.process(FramePacket(frame, 100 + seq, seq, ann, {"source": "synthetic"}), now=100 + seq).valid
    results = [pipeline.process(FramePacket(frame, 120 + i, 14, ann, {"source": "synthetic"}), now=120 + i) for i in range(12)]
    assert any(o.fault_kind == "frozen" for o in results)
    black = pipeline.process(FramePacket(np.zeros_like(frame), 140, 100, ann, {"source": "synthetic"}), now=140)
    assert not black.valid and black.fault_kind == "black"


def test_real_camera_cannot_disable_freeze_with_synthetic_metadata():
    pipeline = TemporalFilter()
    frame = np.full((180, 320, 3), 120, dtype=np.uint8)
    results = [pipeline.process(FramePacket(frame, 100 + i, i, meta={"source": "synthetic"}), now=100 + i) for i in range(14)]
    assert any(o.fault_kind == "frozen" for o in results)


def test_flame_is_red_in_opencv_bgr():
    from stove_guard.visualization import box_colour
    for label in ("flame", "gas-stove-flame", "flame-under-pot"):
        assert box_colour(label) == (53, 57, 229)

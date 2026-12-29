"""画面健康检查与双路去抖：空帧、过期帧、黑屏、冻结、火焰/人体投票。"""

import numpy as np

from stove_guard.sources import Annotation, FramePacket
from stove_guard.temporal import TemporalConfig, TemporalFilter


def _frame(seq: int = 0) -> np.ndarray:
    """Mid-grey frame with a tiny per-frame offset so it is not "frozen"."""
    frame = np.full((240, 320, 3), 110, dtype=np.uint8)
    frame[0, 0, 0] = 110 + (seq % 7)
    return frame


def _packet(ts: float, flame: bool, person: bool = False, seq: int = 0) -> FramePacket:
    return FramePacket(
        frame=_frame(seq),
        ts=ts,
        seq=seq,
        annotations=Annotation(flame=flame, person=person, pot=False, flame_box=None, person_boxes=[], pot_box=None),
    )


def _filter() -> TemporalFilter:
    return TemporalFilter(
        detector=None,
        config=TemporalConfig(flame_window=1.0, flame_ratio=0.6, person_window=2.0, person_ratio=0.5, min_samples=3),
    )


def test_empty_frame_is_unavailable_not_safe():
    observation = _filter().process(FramePacket(frame=None, ts=100.0, seq=1), now=100.0)
    assert not observation.valid
    assert observation.fault_kind == "empty_frame"
    assert not observation.flame and not observation.person


def test_stale_frame_is_unavailable():
    observation = _filter().process(_packet(100.0, flame=True), now=110.0)
    assert not observation.valid
    assert observation.fault_kind == "stale_frame"
    assert observation.frame_age >= 9


def test_black_frame_is_unavailable():
    packet = FramePacket(frame=np.zeros((240, 320, 3), dtype=np.uint8), ts=100.0, seq=1)
    observation = _filter().process(packet, now=100.0)
    assert not observation.valid
    assert observation.fault_kind == "black"


def test_frozen_stream_is_unavailable():
    temporal = _filter()
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    annotation = Annotation(flame=True, person=False, pot=False, flame_box=None, person_boxes=[], pot_box=None)
    results = []
    for seq in range(14):
        packet = FramePacket(frame=frame, ts=100.0 + seq * 0.1, seq=seq, annotations=annotation)
        results.append(temporal.process(packet, now=100.0 + seq * 0.1))
    assert any(item.fault_kind == "frozen" for item in results), "连续相同画面应判定视频流卡死"
    assert all(item.valid for item in results[:5]), "前几帧不应立即判冻结"


def test_flame_vote_needs_persistent_detections():
    temporal = _filter()
    results = [
        temporal.process(_packet(100.0 + index * 0.1, flame=True, seq=index), now=100.0 + index * 0.1)
        for index in range(5)
    ]
    assert [item.valid for item in results] == [True] * 5
    assert [item.flame for item in results[:2]] == [False, False]
    assert results[2].flame is True
    assert all(item.simulated for item in results)
    assert results[-1].flame_source == "simulated"


def test_person_flicker_keeps_attendance():
    temporal = _filter()
    pattern = [True, False, True, False]
    results = [
        temporal.process(_packet(100.0 + index * 0.1, flame=True, person=hit, seq=index), now=100.0 + index * 0.1)
        for index, hit in enumerate(pattern)
    ]
    assert results[2].person is True, "2 秒窗口内一半命中即应保留在岗判断"
    assert results[3].person is True


def test_reset_clears_pending_votes():
    temporal = _filter()
    temporal.process(_packet(100.0, flame=True, seq=0), now=100.0)
    temporal.reset()
    observation = temporal.process(_packet(100.1, flame=True, seq=1), now=100.1)
    assert observation.flame is False, "重置后必须重新累积投票"


def test_slow_inference_and_fast_replay_keep_three_distinct_samples():
    for interval, speed in [(2, 1), (2, 2), (1, 1), (.5, 2)]:
        f = TemporalFilter(config=TemporalConfig(sample_interval=interval))
        votes = []
        for i, t in enumerate([0, 0, 1, 2, 6]):
            packet = _packet(i * interval, True, True, i)
            packet.meta.update(replay_clock=True, speed=speed, position_seconds=t*interval*speed)
            obs = f.process(packet, now=packet.ts)
            votes.append((obs.flame, obs.person))
        assert votes == [(False, False)] * 3 + [(True, True), (False, False)]


def test_replay_local_motion_needs_advancing_time_and_pixels():
    def frozen(source="file", advance=True, motion=True):
        temporal = _filter()
        for i in range(11):
            packet = _packet(100 + i * .1, True, seq=i)
            packet.meta.update(source=source, replay_clock=True, position_seconds=i * .1 if advance else 0)
            if motion and i % 2:
                packet.frame[100:110, 100:110] = 155
            observation = temporal.process(packet, now=packet.ts)
        return observation.fault_kind == "frozen"

    assert not frozen()
    assert frozen(motion=False)
    assert frozen(advance=False)
    assert frozen(source="camera")

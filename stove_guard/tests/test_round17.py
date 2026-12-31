"""CPU checks of automatic model selection, calibrated pot tracking and evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

from stove_guard.detector import Box, FrameDetection, StoveDetector, Zone
from stove_guard.profiles import FLAME, POT, default_cookware, default_flame
from stove_guard.sources import FramePacket
from stove_guard.temporal import TemporalFilter

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/round17"


def test_auto_selection_and_fallback(tmp_path):
    assert default_flame(tmp_path) is default_cookware(tmp_path) is None
    for fn, catalog, keys in [(default_flame, FLAME, ["baseline", "v7", "r13"]),
                              (default_cookware, POT, ["v2", "r15"])]:
        for key in keys:
            weight = tmp_path / catalog[key]
            weight.parent.mkdir(parents=True, exist_ok=True)
            weight.touch()
            assert fn(tmp_path) == weight


def cook_filter():
    zone = Zone.from_dict([[0, 0], [.7, 0], [.7, 1], [0, 1]])
    d = StoveDetector(stove_zone=zone)
    d._mode = "custom"
    tf = TemporalFilter(d)
    frame = np.full((160, 240, 3), 95, dtype=np.uint8)

    def step(t, *pots, present=True, error=""):
        flame = Box(10, 25, 30, 50, .8, "flame")
        d.detect = lambda image, now: FrameDetection(
            ts=now, flame_present=True, flame_confidence=.8, boxes=(flame, *pots),
            pot_present=present, frame_width=240, frame_height=160, source="custom", error=error)
        return tf.process(FramePacket(frame, t, int(10*t)), now=t)

    return tf, step


A = Box(12, 20, 26, 31, .7, "cookware")
B = Box(94, 45, 123, 62, .85, "cookware")
OUTSIDE = Box(200, 12, 230, 48, .95, "cookware")


def test_calibrated_pots_do_not_suppress_flame_or_reuse_boxes():
    tf, step = cook_filter()
    assert step(0, A, B).pot_pending
    assert step(.2, A).pot is None
    hit = step(.4, A, B, OUTSIDE)
    assert hit.pot and hit.pot_confidence == .7 and hit.flame and not hit.pot_pending
    assert [b.label for b in hit.boxes] == ["flame", "cookware"]
    assert step(.6, B).pot_pending
    assert step(.8, B).pot
    absent = step(1., OUTSIDE, present=False)
    assert absent.pot is False and not absent.pot_pending
    assert all(b.label != "cookware" for b in absent.boxes)
    assert step(1.2, B).pot_pending
    tf.reset()
    assert step(1.4, B).pot_pending
    assert step(1.6, B).pot_pending


@pytest.mark.parametrize("kind", ["gap", "duplicate", "error", "unavailable", "absent"])
def test_streak_must_be_contiguous(kind):
    _, step = cook_filter()
    step(0, A)
    step(.2, A)
    if kind == "gap":
        assert step(1.2, A).pot_pending
    elif kind == "duplicate":
        assert step(.2, A).pot_pending
    elif kind == "error":
        assert not step(.4, error="inference_error").valid
    elif kind == "unavailable":
        result = step(.4, present=None)
        assert result.pot is None and not result.pot_pending
    else:
        assert step(.4, present=False).pot is False
    assert step(1.4 if kind == "gap" else .6, A).pot_pending


def test_evidence_intervals_and_runtime(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_round17 import wilson
    from stove_guard.web.model_panel import _round17

    assert wilson(0, 0) is None
    assert wilson(0, 10)[0] == 0 and wilson(10, 10)[1] == 1
    with pytest.raises(ValueError):
        wilson(2, 1)
    records = json.loads((EVIDENCE / "thresholds.json").read_bytes())
    detector = json.loads((EVIDENCE / "detector.json").read_bytes())
    assert not _round17(tmp_path)
    page = _round17(ROOT)
    for task, key, conf in (("flame", "flame_r13", "0.45"), ("cookware", "cookware_r15", "0.35")):
        assert records[key]["sha256"] == detector[task + "_sha"]
        frame = records[key]["test"][conf]
        assert all(frame[k] == v for k, v in detector[task].items())
        for row in records[key]["test"].values():
            for metric, error in [("precision", "fp"), ("recall", "fn")]:
                assert row[metric + "_ci"] == wilson(row["tp"], row["tp"] + row[error])
                assert f"{row[metric]:.1%}" in page
    for name in ("default_cpu", "default_0", "legacy_cpu"):
        result = json.loads((EVIDENCE / (name + ".json")).read_bytes())
        replay = result["replay"]
        assert not replay["simulated"] and len(replay["event_ids"]) == 1
        assert result["snapshot"] and result["end"] == "video_ended" and result["live_events"] == 0
        assert replay["valid_frames"] == replay["processed_frames"] > 0
        times = replay["milestones"]
        assert 0 < times["notice"] < times["warning"] < times["emergency"] < 25
        assert set(result["pages"].values()) == {200}

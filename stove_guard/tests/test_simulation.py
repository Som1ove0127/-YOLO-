"""Interactive 3D uses the same rules but never labels its inputs as live video."""
import json
import struct
from pathlib import Path

import pytest

from stove_guard.simulation import SCRIPT, schedule


def test_kitchen_has_room_cookware_and_articulated_cook():
    root = Path(__file__).resolve().parents[1] / "src/stove_guard/web/static/lab"
    raw = (root / "kitchen.glb").read_bytes()
    magic, version, total, size = struct.unpack("<4sIII", raw[:16])
    assert magic == b"glTF" and version == 2 and total == len(raw)
    model = json.loads(raw[20:20+size])
    names = {node["name"] for node in model["nodes"]}
    assert {"pot", "body", "room"} <= names
    for suffix in "LR":
        assert all(group+suffix in names for group in ("thigh", "calf", "shoe", "arm", "forearm"))
    assert not any("uri" in buf for buf in model["buffers"])
    assert "MIT" in (root / "THREE-LICENSE.txt").read_text(encoding="utf8")


def test_script_only_yields_one_alert_despite_three_levels():
    plan = schedule(SCRIPT)
    assert plan["duration"] == 51
    event, = plan["episodes"]
    assert event["start"] == 3 and event["end"] == 45
    assert event["milestones"] == [[11, "notice"], [19, "warning"], [27, "emergency"]]
    assert plan["frames"][-1] == [48, 2, True, True, "none", None]
    assert schedule(SCRIPT, 10.5)["episodes"] == []
    assert schedule(SCRIPT, 22)["episodes"][0]["reason"] == "monitor_stopped"


def test_pan_and_heat_do_not_reset_until_return_or_shutoff():
    result = schedule([[0, 1, True, False], [3, 3, False, False], [16.5, 3, False, True],
                       [25.25, 1, False, False], [35, 0, True, False]])
    first, second = result["episodes"]
    assert first["milestones"] == [[8, "notice"], [16, "warning"]]
    assert first["end"] == 16.5 and second["trigger"] == 33.25
    assert "人员" in first["reason"] and "火焰" in second["reason"]


@pytest.mark.parametrize("changes", [[], [[3, 1, True, False]], [[0, 4, False, True]],
                                     [[0, 1, False, "false"]], [[0, 1, 1, 0]],
                                     SCRIPT+[[47, 2, True, False]], SCRIPT+[[52, 2, True, False]],
                                     SCRIPT+[[float("nan"), 2, True, False]], SCRIPT*33])
def test_reject_invalid_schedules(changes):
    with pytest.raises(ValueError):
        schedule(changes)
